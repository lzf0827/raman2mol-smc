"""Deterministic closed/missing deployment and formula-held-out rejection."""

import numpy as np
from numba import njit

from phase2a_common import AXES, ILOG, IR, J, LOG, MIN, R, TRI, confidence, divide, ecdf, packed, rank

LINEAR, GATE = "Dual-Linear (OOF)", "Dual-2D-Gate (OOF)"
PIS = (0.0, 0.20, 0.35, 0.50)
METHODS = (R, J, LOG, TRI, IR, ILOG)
QUANTILES = np.linspace(0, 1, 21)
RECTANGLES = np.array([(a, b) for a in QUANTILES for b in QUANTILES])
TARGETS = {"coverage_70": .70, "risk_le_15": .15, "risk_le_10": .10}


def order_blocks(score):
    order = np.argsort(-score, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0) + 1, len(order)]
    return order, ends


@njit(cache=False)
def integrate(counts, groups, mass, errors, ends):
    report = np.empty((len(counts), 4))
    for draw in range(len(counts)):
        x = 0.
        error = 0.
        area = 0.
        partial = 0.
        total = 0.
        for idx in range(len(mass)):
            total += counts[draw, groups[idx]] * mass[idx]
        start = 0
        for end in ends:
            dx, de = 0., 0.
            for idx in range(start, end):
                times = counts[draw, groups[idx]]
                dx += times * mass[idx]
                de += times * errors[idx]
            start = end
            if dx <= 0:
                continue
            frac = de / dx
            area += de
            if x > 0:
                area += (error - frac * x) * np.log1p(dx / x)
            target = .7 * total
            if x < target <= x + dx:
                partial = error + frac * (target - x)
            x += dx
            error += de
        base = min(1., max(0., error / x))
        oracle = base + (1 - base) * np.log1p(-base) if base < 1. else 1.
        report[draw, 0] = area / x
        report[draw, 1] = area / x - oracle
        report[draw, 2] = partial / (.7 * total)
        report[draw, 3] = base
    return report


@njit(cache=False)
def detection(counts, groups, pos, neg, ends):
    report = np.full((len(counts), 2), np.nan)
    for draw in range(len(counts)):
        tp, fp, roc, pr = 0., 0., 0., 0.
        start = 0
        for end in ends:
            dp, dn = 0., 0.
            for idx in range(start, end):
                weight = counts[draw, groups[idx]]
                dp += weight * pos[idx]
                dn += weight * neg[idx]
            start = end
            roc += (tp + .5 * dp) * dn
            tp += dp
            fp += dn
            if dp > 0:
                pr += dp * tp / (tp + fp)
        if tp > 0 and fp > 0:
            report[draw, 0] = roc / (tp * fp)
            report[draw, 1] = pr / tp
    return report


def mixture(n, pi):
    return np.repeat([1 - pi, pi], n)


def integrate_scores(scores, err, masses, boot):
    order, ends = order_blocks(scores)
    if boot is None:
        return integrate(np.ones((1, 1)), np.zeros(len(order), dtype=np.int64), masses[order],
                         (masses * err)[order], ends)[0, 0]
    groups = np.tile(boot.inverse, len(order) // len(boot.inverse))[order]
    return [integrate(boot.counts, groups, (masses * weights)[order], (masses * weights * err)[order], ends)
            for w in boot.query_weights for weights in (np.tile(w, len(order) // len(w)),)]


def signals_in_two_states(panel, matrix, mode):
    missing = panel.valid.copy()
    missing[np.arange(len(missing)), panel.truth] = False
    return {a: np.r_[present, absent[a]]
            for a, present in confidence(matrix, panel.valid, panel.p.get(mode)).items()
            for absent in (confidence(matrix, missing, panel.p.get(mode)),)}


def two_state_errors(panel, matrix):
    wrong = rank(matrix, panel.valid, panel.truth)[0] != 1
    return np.r_[wrong, np.ones(len(wrong), dtype=bool)]


def percentiles(train, values, masses):
    active = train & (masses > 0)
    return np.column_stack([ecdf(values[active, i], values[:, i], masses[active]) for i in range(2)])


def fit_operating_points(q, err, masses):
    accepted = ((q[:, None, :] >= RECTANGLES[None, :, :]).all(axis=2)).astype(float)
    coverage = masses @ accepted / masses.sum()
    risk = divide((masses * err) @ accepted, masses @ accepted)
    feasible_cov = np.flatnonzero(coverage >= .70 - 1e-12)
    # The accept-all rule is always feasible. Minimize risk and break ties by coverage.
    target = int(feasible_cov[np.lexsort((feasible_cov, coverage[feasible_cov],
                                         risk[feasible_cov]))[0]])
    result = {"coverage_70": target}
    for name, upper in TARGETS.items():
        if name != "coverage_70":
            feasible = np.flatnonzero(risk <= upper + 1e-12)
            result[name] = (int(feasible[np.lexsort((feasible, risk[feasible], -coverage[feasible]))[0]])
                            if len(feasible) else None)
    return {key: {"threshold": RECTANGLES[idx].tolist() if idx is not None else None,
                  "train_coverage": float(coverage[idx]) if idx is not None else 0.,
                  "train_risk": float(risk[idx]) if idx is not None else None}
            for key, idx in result.items()}


def dual_oof(panel, signals, err, masses):
    values = np.column_stack((signals["top_logit"], signals["norm_entropy"]))
    folds = np.tile(panel.folds, 2)
    scores = {name: np.full(len(folds), np.nan) for name in (MIN, LINEAR, GATE)}
    decisions = {name: np.zeros(len(folds), bool) for name in TARGETS}
    audits = []
    alpha_grid = sorted(QUANTILES, key=lambda a: abs(a - .5))
    for fold in range(5):
        test = folds == fold
        train = ~test
        q = percentiles(train, values, masses)
        scores[MIN][test] = q[test].min(axis=1)
        mean = np.average(values[train], axis=0, weights=masses[train])
        sd = np.sqrt(np.average((values[train] - mean) ** 2, axis=0, weights=masses[train]))
        z = (values - mean) / np.where(sd > 0, sd, 1)
        losses = [integrate_scores(z[train] @ [a, 1 - a], err[train], masses[train], None)
                  for a in alpha_grid]
        idx = np.argmin(losses)
        alpha = alpha_grid[idx]
        scores[LINEAR][test] = z[test] @ [alpha, 1 - alpha]
        points = fit_operating_points(q[train], err[train], masses[train])
        for name, item in points.items():
            if item["threshold"] is not None:
                decisions[name][test] = (q[test] >= item["threshold"]).all(axis=1)
        # A full nested curve by relaxing/tightening both percentile cutoffs from the 70% anchor.
        scores[GATE][test] = (q[test] - points["coverage_70"]["threshold"]).min(axis=1)
        audits.append({"fold": fold + 1, "train_queries": int(train.sum() // 2),
                       "test_queries": int(test.sum() // 2), "alpha": float(alpha),
                       "mean_abs_rel": mean.tolist(), "std_abs_rel": sd.tolist(),
                       "train_aurc": float(losses[idx]), "rectangle": points})
    assert all(np.isfinite(v).all() for v in scores.values())
    assert np.array_equal(scores[GATE] >= 0, decisions["coverage_70"])
    return scores, decisions, audits


def axis_checks(signals, err, boot):
    n = len(err) // 2
    correct = ~err[:n]
    closed, open_set, open_correct = {}, {}, {}
    for name, signal in signals.items():
        closed[name] = integrate_scores(signal[:n], err[:n], np.ones(n), boot)
        open_set[name], open_correct[name] = [], []
        order, ends = order_blocks(signal)
        groups = np.tile(boot.inverse, 2)[order]
        for w in boot.query_weights:
            neg = np.r_[np.zeros(n), w][order]
            for pos, outcomes in ((w, open_set), (w * correct, open_correct)):
                outcomes[name].append(detection(boot.counts, groups, np.r_[pos, np.zeros(n)][order],
                                                neg, ends))
    return {
        "closed": {a: {"AURC": packed([x[:, 0] for x in closed[a]]),
                       "AURC_reduction_vs_top_logit":
                           packed([x[:, 0] - y[:, 0] for x, y in zip(closed["top_logit"], closed[a])])}
                   for a in AXES},
        **{k: {"signals": {a: {"AUROC": packed([x[:, 0] for x in table[a]]),
                               "AUPRC": packed([x[:, 1] for x in table[a]])} for a in AXES},
               "top_logit_minus_logit_margin_AUROC":
                   packed([x[:, 0] - y[:, 0] for x, y in zip(table["top_logit"], table["logit_margin"])])}
           for k, table in (("all_present_vs_missing", open_set),
                            ("correct_present_vs_missing", open_correct))},
    }


def evaluate(panel, boot, matrices):
    results = {}
    for method in (*METHODS, "IR-only", "Indep-IR"):
        signals = signals_in_two_states(panel, matrices[method], method)
        err = two_state_errors(panel, matrices[method])
        axis = axis_checks(signals, err, boot)
        result = {"signal_decoupling": axis, "deployments": {}}
        if method in METHODS:
            for pi in PIS:
                masses = mixture(len(panel.truth), pi)
                dual, decisions, audits = dual_oof(panel, signals, err, masses)
                curves = {name: integrate_scores(s, err, masses, boot)
                          for name, s in {**signals, **dual}.items()}
                n = len(panel.truth)
                ops = {}
                for target, yes in decisions.items():
                    accept, errors = yes * masses, yes * masses * err
                    coverage = accept[:n] + accept[n:]
                    uncertainty = errors[:n] + errors[n:]
                    ops[target] = {"coverage": boot.ratio(coverage),
                                   "risk": boot.ratio(uncertainty, coverage)}
                result["deployments"][str(pi)] = {
                    "signals": {name: {metric: packed([v[:, i] for v in curve])
                                       for i, metric in enumerate(("AURC", "E-AURC", "risk_at_70", "base_risk"))}
                                for name, curve in curves.items()},
                    "paired_AURC_reduction": {
                        name: {ref: packed([a[:, 0] - b[:, 0] for a, b in zip(curves[ref], curves[name])])
                               for ref in ("norm_entropy", "top_logit")} for name in dual},
                    "rectangle_operating_points": ops, "oof": audits}
        results[method] = result
    return results
