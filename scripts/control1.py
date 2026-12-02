"""Ranking and confidence representation factorial and external channel audit."""

import numpy as np

from phase2d_common import (
    GATE, GATES, INORM, ITRI, LINEAR, MIN, NORM, TRI, apply_rules, areas_delta,
    compare_packed, confidence, curves, dual, missing_mask, operating, pack_curve,
    rank, read, scalar_rules, concatenate_states,
)

RAW = "RawRank_RawConf"
NORMED = "NormRank_NormConf"
WINNER = "NormRank_RawWinnerConf"
MAX = "NormRank_RawMaxConf"
HYBRID = "NormRank_NormRel_RawWinnerAbs"
REVERSE = "RawRank_NormConf"


def cells(panel, present, absent, raw, norm):
    states = []
    ranks = {}
    for valid, matrices in ((panel.valid, present), (missing_mask(panel), absent)):
        r, z = matrices[raw], matrices[norm]
        rr, rw = rank(r, valid, panel.truth)
        nr, nw = rank(z, valid, panel.truth)
        ra, na = confidence(r, valid), confidence(z, valid)
        at_norm_winner = r[np.arange(len(nw)), nw]
        states.append({
            RAW: (ra["top_logit"], ra["norm_entropy"]),
            NORMED: (na["top_logit"], na["norm_entropy"]),
            WINNER: (at_norm_winner, ra["norm_entropy"]),
            MAX: (ra["top_logit"], ra["norm_entropy"]),
            HYBRID: (at_norm_winner, na["norm_entropy"]),
            REVERSE: (na["top_logit"], na["norm_entropy"]),
        })
        if valid is panel.valid:
            ranks = {name: rr if name in (RAW, REVERSE) else nr for name in states[-1]}
            disagreement = int((rw != nw).sum())
        else:
            removed_disagreement = int((rw != nw).sum())
    return states, ranks, disagreement, removed_disagreement


def scalar_operating(panel, signals, masses, errors, scores, audits):
    values = np.column_stack((signals["top_logit"], signals["norm_entropy"]))
    folds = np.tile(panel.folds, 2)
    names = (MIN, LINEAR)
    result = {k: {target: np.zeros(len(masses), bool) for target in dual.TARGETS} for k in names}
    for f, audit in enumerate(audits):
        test = folds == f
        train = ~test
        q = dual.percentiles(train, values, masses)
        sd = np.asarray(audit["std_abs_rel"])
        z = (values - audit["mean_abs_rel"]) / np.where(sd > 0, sd, 1)
        alpha = audit["alpha"]
        reconstructed = {MIN: q.min(axis=1), LINEAR: z @ [alpha, 1 - alpha]}
        for name in names:
            np.testing.assert_array_equal(reconstructed[name][test], scores[name][test])
            rules = scalar_rules(reconstructed[name][train], errors[train], masses[train])
            apply_rules(result[name], test, reconstructed[name], rules)
            audit.setdefault("scalar_cutoffs", {})[name] = rules
    return result


def evaluate(panel, boot, present, absent, frozen):
    result, parity = {}, []
    n = len(panel.truth)
    for raw, norm in ((TRI, NORM), (ITRI, INORM)):
        states, ranks, disagreement, removed = cells(panel, present, absent, raw, norm)
        table = {name: {"top1": boot.ratio(r == 1), "hits": int((r == 1).sum())}
                 for name, r in ranks.items()}
        signals = {k: {label: concatenate_states(states[0][k][i], states[1][k][i])
                       for i, label in enumerate(("top_logit", "norm_entropy"))} for k in ranks}
        errors = {k: np.r_[r != 1, np.ones(n, bool)] for k, r in ranks.items()}
        deployments = {}
        for pi in dual.PIS:
            masses = dual.mixture(n, pi)
            area, rows = {}, {}
            for k, signal in signals.items():
                error = errors[k]
                scores, decisions, audit = dual.dual_oof(panel, signal, error, masses)
                scalar = scalar_operating(panel, signal, masses, error, scores, audit)
                area[k] = curves(scores, error, masses, boot)
                ops = {name: operating(boot, panel.folds, masses, error, mask)
                       for name, mask in {GATE: decisions, **scalar}.items()}
                rows[k] = {"curves": {name: pack_curve(v) for name, v in area[k].items()},
                           "operating_points": ops, "oof": audit}
                ref = {RAW: raw, NORMED: norm}.get(k)
                reference = frozen["abstention"].get(ref, {}).get("deployments", {}).get(str(pi))
                if reference:
                    for gate in GATES:
                        for metric in ("AURC", "E-AURC", "Risk@70", "base_risk"):
                            label = "risk_at_70" if metric == "Risk@70" else metric
                            parity.extend(compare_packed(rows[k]["curves"][gate][metric],
                                                         reference["signals"][gate][label]))
                    for target, entry in reference["rectangle_operating_points"].items():
                        for metric in ("risk", "coverage"):
                            parity.extend(compare_packed(ops[GATE][target][metric], entry[metric]))
            deployments[str(pi)] = {"cells": rows, "paired_delta_aurc": {
                f"{x} minus {y}": {g: areas_delta(area[x][g], area[y][g]) for g in GATES}
                for x in (WINNER, MAX, HYBRID, REVERSE) for y in (NORMED, RAW)}}
        result[raw] = {"queries": n, "intact_winner_disagreement": disagreement,
                       "removed_winner_disagreement": removed, "closed_top1": table,
                       "deployments": deployments,
                       "available_frozen_gate_references": [m for m in (raw, norm)
                           if frozen["abstention"].get(m, {}).get("deployments")]}
    maximum = max(parity)
    if maximum >= 1e-12:
        raise ValueError(f"Frozen deployment parity failed, largest absolute difference {maximum}")
    return result, {"checked_numeric_fields": len(parity), "maximum_absolute_difference": maximum}


def external():
    folder = "b1_phase2c/"
    panel = read(folder + "external_panel.json")
    metrics = read(folder + "metrics_phase2c.json")
    idx = [i for i, q in enumerate(panel["queries"]) if q["source"] == "API × NIST" and q["primary"]]
    rows = []
    from phase2d_common import ROOT

    with np.load(ROOT / folder / "scores_mmm.npz", allow_pickle=False) as scores:
        z = np.stack([scores[k][idx, :, 0].astype(float) for k in ("raman", "ir", "joint")], axis=-1)
    key = "inchi_key_connectivity"
    for k, i in enumerate(idx):
        q = panel["queries"][i]
        candidates = panel["pools"][q[key]]["candidates"]
        ids = [c[key] for c in candidates]
        values = z[k, :len(ids)]
        s = values.std(axis=0)
        zz = np.divide(values - values.mean(axis=0), s, out=np.zeros_like(values), where=s > 0)
        raw, norm = values.sum(axis=1), zz.sum(axis=1)
        raw_w, norm_w = raw.argmax(), norm.argmax()
        truth = ids.index(q[key])
        frozen = metrics["query_details"][i]
        assert q["id"] == frozen["id"]
        assert ids[raw_w] == frozen["winners"][TRI] and ids[norm_w] == frozen["winners"][NORM]
        raw_margin, norm_margin = (float(-np.diff(np.sort(a)[-2:])[0]) for a in (raw, norm))
        # Sign convention for both margins is winner minus runner-up.
        raw_margin, norm_margin = abs(raw_margin), abs(norm_margin)
        reference = norm_w if norm_w != truth else np.argmax(np.where(np.arange(len(ids)) == truth, -np.inf, norm))
        raw_edge, norm_edge = values[truth] - values[reference], zz[truth] - zz[reference]
        without_joint = zz[:, 0] + zz[:, 1]
        rows.append({"id": q["id"], "connectivity": q[key], "formula": q["formula"], "K": len(ids),
                     "s_R_I_J": s.tolist(), "raw_winner": ids[raw_w], "norm_winner": ids[norm_w],
                     "raw_hit": bool(raw_w == truth), "norm_hit": bool(norm_w == truth),
                     "raw_winner_margin": raw_margin, "norm_winner_margin": norm_margin,
                     "raw_truth_margin": float(raw[truth] - np.delete(raw, truth).max()),
                     "norm_truth_margin": float(norm[truth] - np.delete(norm, truth).max()),
                     "comparison_distractor": ids[reference],
                     "raw_truth_minus_comparison_R_I_J": raw_edge.tolist(),
                     "norm_truth_minus_comparison_R_I_J": norm_edge.tolist(),
                     "normalized_R_I_without_J_hit": bool(without_joint.argmax() == truth),
                     "joint_alone_hit": bool(values[:, 2].argmax() == truth),
                     "joint_smallest_sd": bool(s[2] < min(s[:2]))})
    failures = [r for r in rows if r["raw_hit"] and not r["norm_hit"]]
    assert len(rows) == 24 and len(failures) == 3
    return {"queries": rows, "raw_hit_to_norm_miss": [r["id"] for r in failures],
            "joint_smallest_sd_in_loss_cases": sum(r["joint_smallest_sd"] for r in failures),
            "remove_normalized_joint_restores_truth_in_loss_cases":
                sum(r["normalized_R_I_without_J_hit"] for r in failures)}

