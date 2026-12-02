"""Raman-only IR queues, analytic random controls and two-stage OOF policies."""

import numpy as np

from eval_gated_fusion import apply_hybrid, fit_hybrid, gating_inputs
from phase2a_common import AXES, HYBRID, ILOG, IR, J, LOG, MIN, R, TRI, confidence, divide, ecdf, packed, rank

BUDGETS = (.10, .20, .30, .50, 1.)
ENGINES = (J, LOG, TRI, HYBRID, ILOG)
QUEUES = (*AXES, MIN)


def purchase_count(n, fraction):
    return int(np.floor(n * fraction + .5))


def purchase(priority, eligible, count):
    idx = np.flatnonzero(eligible)
    order = idx[np.argsort(priority[idx], kind="stable")]
    picked = np.zeros(len(priority), bool)
    picked[order[:count]] = True
    return picked


def dual_priority(signals, train):
    return np.minimum(*(ecdf(signals[k][train], signals[k]) for k in ("top_logit", "norm_entropy")))


def heldout_queues(panel, closed):
    result = {}
    for base in (R, IR):
        raw = closed[base]
        score = np.zeros(len(panel.truth))
        for fold in range(5):
            test = panel.folds == fold
            score[test] = dual_priority(raw, ~test)[test]
        result[base] = {**raw, MIN: score}
    return result


def budget_stats(boot, original, full, measured, random_probability):
    gain = full.astype(float) - original
    actual_gain = measured * gain
    random_gain = random_probability * gain
    rows = boot.sums(np.c_[original, full, gain, actual_gain, random_gain, measured,
                          np.ones(len(original))])
    ratios = [divide(a[:, 3], a[:, 2]) for a in rows]
    # A nonpositive all-IR improvement has no meaningful recovered-benefit fraction.
    for values, a in zip(ratios, rows):
        values[a[:, 2] <= 0] = np.nan
    return {
        "measured": int(measured.sum()), "rescues": int(np.sum(measured & (gain > 0))),
        "harms": int(np.sum(measured & (gain < 0))), "net_correct": int(actual_gain.sum()),
        "random_expected_net_correct": float(random_gain.sum()),
        **{k: packed([divide(v(a), a[:, 6]) for a in rows]) for k, v in {
            "Raman_top1": lambda a: a[:, 0], "all_IR_top1": lambda a: a[:, 1],
            "all_IR_gain": lambda a: a[:, 2], "gain": lambda a: a[:, 3],
            "Top1": lambda a: a[:, 0] + a[:, 3], "random_expected_Top1": lambda a: a[:, 0] + a[:, 4],
            "gain_vs_random": lambda a: a[:, 3] - a[:, 4], "measurement_rate": lambda a: a[:, 5],
        }.items()},
        "fraction_of_all_IR_gain": packed(ratios),
    }


def quotas(folds, budget):
    sizes = np.bincount(folds, minlength=5)
    exact = sizes * budget
    counts = exact.astype(int)
    residual = purchase_count(len(folds), budget) - counts.sum()
    counts[np.argsort(-(exact - counts), kind="stable")[:residual]] += 1
    return counts


def tune_budget(train, budget, priorities, correct, engine_correct):
    best = None
    k = purchase_count(int(train.sum()), budget)
    for engine in ENGINES:
        base = IR if engine == ILOG else R
        gain = engine_correct[engine].astype(float) - correct[base]
        for queue in QUEUES:
            bought = purchase(priorities[base][queue], train, k)
            total = correct[base][train].sum() + gain[bought].sum()
            if best is None or total > best[0]:
                best = (int(total), engine, queue)
    return best


def closed_signals(panel, matrices, methods):
    return {m: confidence(matrices[m], panel.valid, panel.p.get(m)) for m in methods}


def evaluate(panel, boot, matrices):
    n = len(panel.truth)
    everyone = np.ones(n, bool)
    correct = {m: rank(matrices[m], panel.valid, panel.truth)[0] == 1 for m in (*ENGINES, R, IR)}
    closed = closed_signals(panel, matrices, (*ENGINES, R, IR))
    queue_scores = heldout_queues(panel, closed)
    fixed = {}
    for budget in BUDGETS:
        k = purchase_count(n, budget)
        fixed[str(budget)] = {
            engine: {sig: budget_stats(boot, correct[base], correct[engine],
                                       purchase(queue_scores[base][sig], everyone, k), k / n)
                     for sig in QUEUES}
            for engine in ENGINES for base in (IR if engine == ILOG else R,)}

    # For each outer fold, use its fitted hybrid even when calibrating on the training part.
    gates = gating_inputs(panel, panel.valid)
    fold_cache = []
    for fold in range(5):
        train = panel.folds != fold
        spec = fit_hybrid(train, gates, correct)
        hybrid = apply_hybrid(spec, gates, matrices)
        assert np.array_equal(hybrid[~train], matrices[HYBRID][~train])
        fold_correct = {**correct, HYBRID: rank(hybrid, panel.valid, panel.truth)[0] == 1}
        fold_closed = {**closed, HYBRID: confidence(hybrid, panel.valid)}
        priorities = {base: {**closed[base], MIN: dual_priority(closed[base], train)} for base in (R, IR)}
        fold_cache.append((train, fold_correct, fold_closed, priorities))

    adaptive = {}
    for budget in BUDGETS:
        bought = np.zeros(n, bool)
        original, full = np.zeros(n, bool), np.zeros(n, bool)
        random_prob = np.zeros(n)
        audit = []
        counts = quotas(panel.folds, budget)
        for fold, (train, fold_correct, _, priorities) in enumerate(fold_cache):
            test = ~train
            train_hits, engine, signal = tune_budget(train, budget, priorities, correct, fold_correct)
            base = IR if engine == ILOG else R
            selected = purchase(priorities[base][signal], test, counts[fold])
            bought |= selected
            original[test], full[test] = correct[base][test], fold_correct[engine][test]
            random_prob[test] = counts[fold] / test.sum()
            audit.append({"fold": fold + 1, "engine": engine, "queue": signal,
                          "train_correct": train_hits, "test_measured": int(selected.sum()),
                          "test_queries": int(test.sum())})
        assert bought.sum() == purchase_count(n, budget)
        adaptive[str(budget)] = {**budget_stats(boot, original, full, bought, random_prob), "oof": audit}
    return {"fixed_policies": fixed, "adaptive_policy": adaptive,
            "two_stage": two_stage(panel, boot, correct, fold_cache)}


def two_stage(panel, boot, original, fold_cache):
    n = len(panel.truth)
    cover_targets = (1., .95, .90, .85, .80, .75, .70, .60, .50, .40, .30, .20, .10)
    rows = []
    for budget in (0., *BUDGETS):
        for engine in (ENGINES if budget else (J, ILOG)):
            base = IR if engine == ILOG else R
            success, measured = np.zeros(n, bool), np.zeros(n, bool)
            accepts = np.zeros((len(cover_targets), n), bool)
            audits = []
            counts = quotas(panel.folds, budget)
            for fold, (train, correct, closed, priorities) in enumerate(fold_cache):
                test = ~train
                queue = priorities[base]["norm_entropy"]
                bought_train = purchase(queue, train, purchase_count(int(train.sum()), budget))
                bought_test = purchase(queue, test, counts[fold])
                bought = bought_train | bought_test
                # Each stage uses its own train-fold ECDF, then one threshold on the routed train batch.
                score = np.where(bought, dual_priority(closed[engine], train), dual_priority(closed[base], train))
                ordered = np.sort(score[train])[::-1]
                thresholds = [None if t == 1. else float(ordered[int(np.ceil(t * len(ordered))) - 1])
                              for t in cover_targets]
                for target, threshold in enumerate(thresholds):
                    accepts[target, test] = True if threshold is None else score[test] >= threshold
                success[test] = np.where(bought_test[test], correct[engine][test], original[base][test])
                measured |= bought_test
                audits.append({"fold": fold + 1, "thresholds": thresholds,
                               "train_measured": int(bought_train.sum()), "test_measured": int(bought_test.sum())})
            assert measured.sum() == purchase_count(n, budget)
            for i, (target, keep) in enumerate(zip(cover_targets, accepts, strict=True)):
                data = boot.sums(np.c_[measured, keep, success & keep, success, np.ones(n)])
                rows.append({"budget": budget, "engine": engine if budget else base, "training_target": target,
                             "measured": int(measured.sum()), "accepted": int(keep.sum()),
                             "correct_accepted": int((success & keep).sum()),
                             "IR_cost": packed([a[:, 0] / a[:, 4] for a in data]),
                             "coverage": packed([a[:, 1] / a[:, 4] for a in data]),
                             "precision": packed([divide(a[:, 2], a[:, 1]) for a in data]),
                             "precision_gain_vs_same_policy_without_rejection":
                                 packed([divide(a[:, 2], a[:, 1]) - a[:, 3] / a[:, 4] for a in data]),
                             "oof": [{**{k: v for k, v in item.items() if k != "thresholds"},
                                      "threshold": item["thresholds"][i]} for item in audits]})
    frontiers = {}
    for avg in ("Micro", "Formula-Macro"):
        frontiers[avg] = {}
        for label, allowed in (("all_budgets", [*range(len(rows))]),
                               ("30_percent", [i for i, r in enumerate(rows) if r["budget"] == .30])):
            points = [(i, (-row["IR_cost"][avg]["estimate"], row["coverage"][avg]["estimate"],
                           row["precision"][avg]["estimate"])) for i in allowed for row in (rows[i],)
                      if row["precision"][avg]["estimate"] is not None]
            frontiers[avg][label] = [
                i for i, x in points if not any(all(a >= b - 1e-12 for a, b in zip(y, x))
                                               and any(a > b + 1e-12 for a, b in zip(y, x))
                                               for _, y in points)]
    return {"points": rows, "pareto_point_indices": frontiers}
