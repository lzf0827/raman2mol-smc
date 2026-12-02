"""Replay routing, branch execution and rejection inside each outer split."""

import numpy as np

from phase2d_common import (
    GATE, GATES, ITRI, J, IR, LINEAR, MIN, R, TRI, apply_rules, areas_delta, curves,
    dual, operating, pack_curve, rank, scalar_rules, selective,
)

BUDGET = .30


def routing(panel, priority, base_error, upgrade_error):
    n = len(panel.truth)
    quotas = selective.quotas(panel.folds, BUDGET)
    assert quotas.sum() == selective.purchase_count(n, BUDGET)
    assignments, audit = [], []
    for f, quota in enumerate(quotas):
        held = panel.folds == f
        ref = np.sort(priority[:n][~held], kind="stable")
        k = selective.purchase_count(len(ref), BUDGET)
        tau = ref[k]
        bought = priority < tau
        batch = selective.purchase(priority[:n], held, quota)
        batch_correct = ~np.where(batch, upgrade_error[:n], base_error[:n])
        assignments.append(bought)
        audit.append({"fold": f + 1, "tau_IR": float(tau), "intact_train": len(ref),
                      "target_train_ir_count": k, "intact_train_ir": int(bought[:n][~held].sum()),
                      "ties_at_cutoff_intact_train": int((ref == tau).sum()),
                      "intact_heldout": int(held.sum()), "intact_heldout_ir": int(bought[:n][held].sum()),
                      "removed_heldout_ir": int(bought[n:][held].sum()),
                      "exact_intact_batch_quota": int(batch.sum()),
                      "exact_intact_batch_hits": int(batch_correct[held].sum()),
                      "intact_routing_overlap_online_batch": int((batch & bought[:n]).sum())})
    return assignments, audit


def fit_fold(values, errors, masses, bought, train, test, scores, decisions):
    q = np.zeros_like(values)
    branch_counts = []
    for branch in (False, True):
        use = bought == branch
        active = use & train & (masses > 0)
        if active.any():
            # Frozen right-continuous ECDF using state masses. Only this fold's training rows fit it.
            q[use] = dual.percentiles(active, values, masses)[use]
        else:
            assert not (use & (masses > 0)).any(), "Positive-mass branch has no calibration training data"
        branch_counts.append({"branch": "IR" if branch else "Raman", "train_rows": int((train & use).sum()),
                              "positive_mass_train_rows": int(active.sum()), "train_mass": float(masses[active].sum()),
                              "heldout_rows": int((test & use).sum()),
                              "heldout_positive_mass_rows": int((test & use & (masses > 0)).sum())})

    mean = np.average(q[train], axis=0, weights=masses[train])
    sd = np.sqrt(np.average((q[train] - mean) ** 2, axis=0, weights=masses[train]))
    standardized = (q - mean) / np.where(sd > 0, sd, 1)
    grid = sorted(dual.QUANTILES, key=lambda a: abs(a - .5))
    loss = [dual.integrate_scores(standardized[train] @ [a, 1 - a], errors[train], masses[train], None)
            for a in grid]
    alpha = grid[np.argmin(loss)]
    scalar = {MIN: q.min(axis=1), LINEAR: standardized @ [alpha, 1 - alpha]}
    audit = {"branch_ECDF": branch_counts, "alpha": float(alpha),
             "mean_percentile_abs_rel": mean.tolist(), "sd_percentile_abs_rel": sd.tolist()}
    for name, s in scalar.items():
        scores[name][test] = s[test]
        rules = scalar_rules(s[train], errors[train], masses[train])
        audit[name] = rules
        apply_rules(decisions[name], test, s, rules)
    rect = dual.fit_operating_points(q[train], errors[train], masses[train])
    for key, point in rect.items():
        if point["threshold"] is not None:
            decisions[GATE][key][test] = (q[test] >= point["threshold"]).all(axis=1)
    scores[GATE][test] = (q[test] - rect["coverage_70"]["threshold"]).min(axis=1)
    return {**audit, GATE: rect}


def replay(panel, boot, axes, errors, buys, policy):
    n = len(panel.truth)
    base, upgrade = axes
    base_err, upgrade_err = errors
    if policy == "Random-30%":
        # Each query has both branches under an independent Bernoulli acquisition policy.
        values = np.concatenate((base, upgrade))
        fixed_error = np.r_[base_err, upgrade_err]
        template = np.repeat([False, True], 2 * n)
        buys = [template] * 5
        branch_probabilities = np.repeat([1 - BUDGET, BUDGET], 2 * n)
    else:
        branch_probabilities = np.ones(2 * n)
    repeats = len(branch_probabilities) // (2 * n)
    folds = np.tile(panel.folds, 2 * repeats)
    deployment, all_curves = {}, {}
    for pi in dual.PIS:
        masses = np.tile(dual.mixture(n, pi), repeats) * branch_probabilities
        scores = {g: np.full(len(folds), np.nan) for g in GATES}
        decisions = {g: {t: np.zeros(len(folds), bool) for t in dual.TARGETS} for g in GATES}
        oof_err = np.zeros(len(folds), bool)
        oof_buy = np.zeros(len(folds), bool)
        audits = []
        for f, bought in enumerate(buys):
            test = folds == f
            train = ~test
            if repeats == 1:
                values = np.where(bought[:, None], upgrade, base)
                fixed_error = np.where(bought, upgrade_err, base_err)
            oof_buy[test], oof_err[test] = bought[test], fixed_error[test]
            audits.append({"fold": f + 1, **fit_fold(values, fixed_error, masses, bought, train,
                                                      test, scores, decisions)})
        assert all(np.isfinite(v).all() for v in scores.values())
        assert np.array_equal(scores[GATE] >= 0, decisions[GATE]["coverage_70"])
        all_curves[str(pi)] = curves(scores, oof_err, masses, boot)
        buy = (oof_buy * branch_probabilities).reshape(repeats, 2, n).sum(axis=0)
        correct = (~oof_err * branch_probabilities).reshape(repeats, 2, n).sum(axis=0)[0]
        deployment[str(pi)] = {
            "intact_IR_rate": boot.ratio(buy[0]), "removed_IR_rate": boot.ratio(buy[1]),
            "mixed_IR_rate": boot.ratio((1 - pi) * buy[0] + pi * buy[1]),
            "closed_top1": boot.ratio(correct), "closed_hits_or_expected_hits": float(correct.sum()),
            "curves": {g: pack_curve(a) for g, a in all_curves[str(pi)].items()},
            "operating_points": {g: operating(boot, panel.folds, masses, oof_err, d) for g, d in decisions.items()},
            "oof": audits}
    return deployment, all_curves


def evaluate(panel, boot, present, present_axes, absent_axes):
    n = len(panel.truth)
    engines = {"E2E-TriLogitSum": (R, TRI), "E2E-JointMMM": (R, J), "E2E-IndepTri": (IR, ITRI)}
    errors = {m: dual.two_state_errors(panel, present[m]) for m in {m for pair in engines.values() for m in pair}}
    axes = {m: np.concatenate([np.column_stack([table[m][s] for s in ("top_logit", "norm_entropy")])
                              for table in (present_axes, absent_axes)]) for m in errors}
    zero_ir, result = {}, {}
    for label, (base, upgrade) in engines.items():
        print(f"    {label}", flush=True)
        pair = (axes[base], axes[upgrade])
        err = (errors[base], errors[upgrade])
        route, audit = routing(panel, axes[base][:, 1], *err)
        deployed, area = {}, {}
        policies = {"Entropy-30%": route, "0%-IR": [np.zeros(2 * n, bool)] * 5,
                    "Random-30%": None, "100%-IR": [np.ones(2 * n, bool)] * 5}
        for policy, buys in policies.items():
            if policy == "0%-IR" and base in zero_ir:
                deployed[policy], area[policy] = zero_ir[base]
            else:
                deployed[policy], area[policy] = replay(panel, boot, pair, err, buys, policy)
                if policy == "0%-IR":
                    zero_ir[base] = deployed[policy], area[policy]
        paired = {pi: {f"Entropy-30% minus {p}": {g: areas_delta(a[g], area[p][pi][g]) for g in GATES}
                       for p in policies if p != "Entropy-30%"} for pi, a in area["Entropy-30%"].items()}
        result[label] = {"Raman_branch": base, "IR_branch": upgrade, "routing_audit": audit,
                         "exact_batch_quota": sum(r["exact_intact_batch_quota"] for r in audit),
                         "exact_batch_closed_hits": sum(r["exact_intact_batch_hits"] for r in audit),
                         "policies": deployed, "paired_delta_aurc": paired}
    return result

