
"""Fixed-route abstention and intact-pool calibration on Phase 2D frozen scores."""
import hashlib
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
from release_io import OUTPUT as OUT

import phase2d_common as p
import control2
import control4
import numpy as np
import sklearn
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

PIS = (.20, .35, .50)
BRANCH, POOL, LOGISTIC = "Branch-ECDF", "Pooled-ECDF", "Branch-Aware Logistic"
ONLINE, RANDOM = "Entropy-30%", "Random-30%"
RAW, MAX, BOTH = ("raw_sigmoid_of_pool_max", "oof_logistic_max_only",
                  "oof_logistic_max_and_entropy")
ENGINE_PATHS = {"E2E-TriLogitSum": (p.R, p.TRI), "E2E-JointMMM": (p.R, p.J),
                "E2E-IndepTri": (p.IR, p.ITRI)}


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exact(actual, expected, label):
    assert actual == expected, label


def logistic(x, correct, train, test, weights=None):
    weight = None if weights is None else weights[train]
    mean = np.average(x[train], axis=0, weights=weight)
    sd = np.sqrt(np.average((x[train] - mean) ** 2, axis=0, weights=weight))
    sd = np.where(sd > 0, sd, 1)
    z = (x - mean) / sd
    model = LogisticRegression(C=1., solver="lbfgs", tol=1e-9, max_iter=500)
    model.fit(z[train], correct[train], sample_weight=weight)
    return model.predict_proba(z[test])[:, 1]


def calibration(panel, boot, present, reference):
    z = present[p.TRI]
    a = p.confidence(z, panel.valid)
    x = np.c_[a["top_logit"], a["norm_entropy"]]
    correct = p.rank(z, panel.valid, panel.truth)[0] == 1
    probs = {RAW: expit(x[:, 0]), MAX: np.empty(len(x)), BOTH: np.empty(len(x))}
    for fold in range(5):
        test = panel.folds == fold
        for name, features in ((MAX, x[:, :1]), (BOTH, x)):
            probs[name][test] = logistic(features, correct, ~test, test)
    metrics, draws = {}, {}
    for name, prob in probs.items():
        metrics[name], draws[name] = control4.calibration_metrics(boot, prob, correct)
    exact(metrics[RAW], reference[RAW], RAW)
    exact(metrics[BOTH], reference["oof_logistic"], BOTH)
    paired = {f"{left} minus {right}": {
        name: p.packed([a[i] - b[i] for a, b in zip(draws[left], draws[right], strict=True)])
        for i, name in enumerate(("Brier", "ECE_10"))}
        for left, right in ((MAX, RAW), (BOTH, MAX), (BOTH, RAW))}
    exact(paired[f"{BOTH} minus {RAW}"], reference["calibrated_minus_raw"], "calibration contrast")
    return {"metrics": metrics, "paired": paired, "maximum_shared_baseline_difference": 0.}


def state_digest(*arrays):
    h = hashlib.sha256()
    for data in arrays:
        h.update(np.asarray(data, dtype="<i8").tobytes())
    return h.hexdigest()


def replay(panel, boot, pi, route, axes, errors, winners, reference, policy):
    n = len(panel.truth)
    random = policy == RANDOM
    repeats = 2 if random else 1
    folds = np.tile(panel.folds, 2 * repeats)
    missing = np.tile(np.repeat([False, True], n), repeats)
    probabilities = (np.repeat([1 - control2.BUDGET, control2.BUDGET], 2 * n)
                     if random else np.ones(2 * n))
    masses = np.tile(p.dual.mixture(n, pi), repeats) * probabilities
    branches = np.repeat([False, True], 2 * n) if random else None
    names = (BRANCH, LOGISTIC) if random else (BRANCH, POOL, LOGISTIC)
    scores = {name: np.full(len(folds), np.nan) for name in names}
    legacy = {g: np.full(len(folds), np.nan) for g in p.GATES}
    decisions = {g: {t: np.zeros(len(folds), bool) for t in p.dual.TARGETS} for g in p.GATES}
    oof_error, oof_buy = np.zeros(len(folds), bool), np.zeros(len(folds), bool)
    oof_winner = np.full(len(folds), -1, dtype=int)
    audit = []
    for f in range(5):
        test = folds == f
        train = ~test
        bought = branches if random else route[f]
        if random:
            values, err, winner = (np.concatenate(arr) for arr in (axes, errors, winners))
        else:
            values = np.where(bought[:, None], axes[1], axes[0])
            err = np.where(bought, errors[1], errors[0])
            winner = np.where(bought, winners[1], winners[0])
        oof_buy[test], oof_error[test], oof_winner[test] = bought[test], err[test], winner[test]
        audit.append({"fold": f + 1, **control2.fit_fold(values, err, masses, bought, train,
                                                       test, legacy, decisions)})
        features = np.c_[values, bought, values * bought[:, None]]
        scores[LOGISTIC][test] = logistic(features, ~err, train, test, masses)
        if not random:
            q = p.dual.percentiles(train, values, masses)
            rect = p.dual.fit_operating_points(q[train], err[train], masses[train])
            scores[POOL][test] = (q[test] - rect["coverage_70"]["threshold"]).min(axis=1)
    scores[BRANCH] = legacy[p.GATE]
    assert np.all(oof_winner >= 0) and all(np.isfinite(s).all() for s in scores.values())
    assert np.array_equal(oof_error, missing | (oof_winner != np.tile(panel.truth, 2 * repeats)))
    exact(audit, reference["oof"], "branch gate fit")
    for key, decision in decisions.items():
        exact(p.operating(boot, panel.folds, masses, oof_error, decision),
              reference["operating_points"][key], key)
    buy = (oof_buy * probabilities).reshape(repeats, 2, n).sum(axis=0)
    correct = (~oof_error * probabilities).reshape(repeats, 2, n).sum(axis=0)[0]
    for key, arr in (("intact_IR_rate", buy[0]), ("removed_IR_rate", buy[1]),
                     ("mixed_IR_rate", (1 - pi) * buy[0] + pi * buy[1]), ("closed_top1", correct)):
        exact(boot.ratio(arr), reference[key], key)
    exact(float(correct.sum()), reference["closed_hits_or_expected_hits"], "intact hits")
    diagnostics = {}
    for branch, name in ((False, "Raman"), (True, "IR")):
        mass = masses * (oof_buy == branch)
        intact = mass * ~missing
        diagnostic = {}
        for avg, weights in zip(p.AVERAGES, boot.query_weights, strict=True):
            w = np.tile(weights, 2 * repeats)
            diagnostic[avg] = {"missing_pool_fraction": float(w @ (mass * missing) / (w @ mass)),
                               "mixed_error_rate": float(w @ (mass * oof_error) / (w @ mass)),
                               "intact_error_rate": float(w @ (intact * oof_error) / (w @ intact))}
        diagnostics[name] = diagnostic
    curves = p.curves(scores, oof_error, masses, boot)
    packed = {key: p.pack_curve(value) for key, value in curves.items()}
    exact(packed[BRANCH], reference["curves"][p.GATE], "branch gate metrics")
    return {"branch_diagnostics": diagnostics, "curves": packed,
            "mixed_IR_rate": reference["mixed_IR_rate"],
            "intact_IR_rate": reference["intact_IR_rate"],
            "removed_IR_rate": reference["removed_IR_rate"], "closed_top1": reference["closed_top1"],
            "route_and_candidate_index_sha256": state_digest(oof_buy, oof_winner, oof_error)}, curves


def fixed_route(panel, boot, present, absent, reference):
    ax = (p.axes(panel, present, panel.valid), p.axes(panel, absent, p.missing_mask(panel)))
    out = {}
    for engine, names in ENGINE_PATHS.items():
        values = tuple(np.concatenate([np.c_[a[name]["top_logit"], a[name]["norm_entropy"]]
                                       for a in ax]) for name in names)
        errors = tuple(p.dual.two_state_errors(panel, present[name]) for name in names)
        winners = tuple(np.concatenate([p.rank(m[name], mask, panel.truth)[1]
                                       for m, mask in ((present, panel.valid), (absent, p.missing_mask(panel)))])
                        for name in names)
        routes, audit = control2.routing(panel, values[0][:, 1], *errors)
        frozen = reference[engine]
        exact(audit, frozen["routing_audit"], "routing audit")
        out[engine] = {}
        for pi in PIS:
            print(f"  {engine} at pi={pi}", flush=True)
            by_policy, arrays = {}, {}
            for policy in (ONLINE, RANDOM):
                by_policy[policy], arrays[policy] = replay(
                    panel, boot, pi, routes, values, errors, winners, frozen["policies"][policy][str(pi)], policy)
            on, rand = arrays[ONLINE], arrays[RANDOM]
            contrast = {
                "Logistic Online minus Branch-ECDF Online": (on[LOGISTIC], on[BRANCH]),
                "Pooled-ECDF Online minus Branch-ECDF Online": (on[POOL], on[BRANCH]),
                "Logistic Online minus Branch-ECDF Random": (on[LOGISTIC], rand[BRANCH]),
                "Logistic Online minus Logistic Random": (on[LOGISTIC], rand[LOGISTIC]),
                "Branch-ECDF Online minus Branch-ECDF Random": (on[BRANCH], rand[BRANCH]),
            }
            paired = {name: p.areas_delta(*pair) for name, pair in contrast.items()}
            exact(paired["Branch-ECDF Online minus Branch-ECDF Random"],
                  frozen["paired_delta_aurc"][str(pi)][f"{ONLINE} minus {RANDOM}"][p.GATE],
                  "branch gate paired contrast")
            out[engine][str(pi)] = {"policies": by_policy, "paired_delta_aurc": paired}
    return out


def report(results):
    lines = ["# Phase 2E fixed-route and calibration controls", "",
             "Frozen scores, five formula folds, seed 624 and paired formula-cluster intervals. "
             "The same candidate winner and acquisition decision feed all abstention rules in each policy. "
             "Random routing uses its analytical 70:30 branch masses. Gates use the specified missing-pool prevalence.", "",
             "Routing audits, expected/realized spend, intact hits, gate fits, operating points, curve metrics "
             "and shared calibration baselines matched Phase 2D exactly. Phase 2D stores aggregate "
             "routing and hit audits, so candidate-index hashes here record the deterministic replay.", ""]
    for panel in results["E1"]:
        lines += [f"## {panel} at 35% missing-pool prevalence", ""]
        for engine, vals in results["E1"][panel].items():
            row = vals["0.35"]
            lines += [f"### {engine}", ""]
            for name, scores in row["paired_delta_aurc"].items():
                v = scores["Micro"]
                lo, hi = v["ci95"]
                lines.append(f"- {name} {100*v['estimate']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] pp")
            lines.append("")
        lines += ["### Intact-pool calibration", "",
                  "| Estimator | Micro Brier | Micro ECE | Formula-macro Brier | Formula-macro ECE |",
                  "|---|---:|---:|---:|---:|"]
        for name, vals in results["E2"][panel]["metrics"].items():
            cols = [f"{vals[m][a]['estimate']:.5f}" for a in p.AVERAGES for m in ("Brier", "ECE_10")]
            lines.append("| " + " | ".join([name, *cols]) + " |")
        lines.append("")
    (OUT / "phase2e_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(reference):
    sources = {p.SDBS: "b1_phase2a/metrics_phase2a.json", p.MOLS: "b1_phase2b/metrics_phase2b.json"}
    results = {"bootstrap": {"seed": 624, p.SDBS: 10000, p.MOLS: 5000}, "E1": {}, "E2": {},
               "maximum_shared_baseline_difference": 0.}
    assert p.stats.SEED == results["bootstrap"]["seed"]
    original_integrate = p.dual.integrate
    with ThreadPoolExecutor(p.vb.STAT_WORKERS) as workers:
        p.dual.integrate = p.vb.parallel_draws(p.dual.integrate, workers)
        for dataset, views in p.load().items():
            print(dataset, flush=True)
            p.set_targets(dataset)
            panel = views["full"]
            p.fold_parity(panel, p.read(sources[dataset])["panels"]["full"])
            boot = p.bootstrap(dataset, panel.formulas)
            assert len(boot.counts) - 1 == results["bootstrap"][dataset]
            present = p.vb.fusion_matrices(panel)
            absent = p.vb.fusion_matrices(panel, p.missing_mask(panel))
            results["E2"][dataset] = calibration(panel, boot, present,
                reference["control4_fusion_and_baselines"][dataset]["calibration"])
            results["E1"][dataset] = fixed_route(panel, boot, present, absent,
                reference["control2_end_to_end_replay"][dataset])
    p.dual.integrate = original_integrate
    return results
