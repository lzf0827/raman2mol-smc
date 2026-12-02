"""Formula-cluster statistics shared by the B1 evaluation."""

import numpy as np
from scipy.special import xlogy

B, SEED = 10_000, 624
AVERAGES = ("Micro", "Formula-Macro")
COVERAGES = (0.9, 0.8, 0.7, 0.6, 0.5)


def divide(num, den):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan),
                     where=np.asarray(den) > 0)


def summary(values):
    samples = values[1:][np.isfinite(values[1:])]
    point = float(values[0]) if np.isfinite(values[0]) else None
    bounds = np.quantile(samples, [0.025, 0.975]).tolist() if len(samples) else None
    return {"estimate": point, "ci95": bounds, "valid_bootstrap_draws": int(len(samples)),
            "CI_EXCLUDES_ZERO": bool(bounds[0] > 0 or bounds[1] < 0) if bounds else None}


class Clusters:
    def __init__(self, formulas):
        self.names, self.index, self.sizes = np.unique(formulas, return_inverse=True,
                                                       return_counts=True)
        g = len(self.names)
        draws = np.random.default_rng(SEED).integers(g, size=(B, g))
        counts = np.zeros((B + 1, g), dtype=np.int16)
        counts[0] = 1
        np.add.at(counts, (np.arange(1, B + 1)[:, None], draws), 1)
        self.micro = counts[:, self.index]

    def weights(self, average):
        if average == "Micro":
            return self.micro
        return self.micro / self.sizes[self.index]

    def ratio(self, num, den=None):
        if den is None:
            den = np.ones(len(self.index))
        return {average: summary(divide(w @ np.asarray(num, dtype=float),
                                       w @ np.asarray(den, dtype=float)))
                for average in AVERAGES for w in (self.weights(average),)}

    def describe(self):
        return {"queries": len(self.index), "formulas": len(self.names)}


def descending_blocks(score):
    order = np.argsort(-score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order]) != 0) + 1]
    return order, starts


def risk_curve(weights, score, error):
    order, starts = descending_blocks(score)
    sorted_weights = weights[:, order]
    mass = np.add.reduceat(sorted_weights, starts, axis=1, dtype=float)
    misses = np.add.reduceat(sorted_weights * error[order], starts, axis=1, dtype=float)
    total = mass.sum(axis=1, keepdims=True)
    mass /= total
    misses /= total
    end_x, end_e = mass.cumsum(axis=1), misses.cumsum(axis=1)
    start_x, start_e = end_x - mass, end_e - misses
    density = np.nan_to_num(divide(misses, mass), nan=0.0)
    log_ratio = np.log1p(np.divide(mass, start_x, out=np.zeros_like(mass), where=start_x > 0))
    aurc = (misses + (start_e - density * start_x) * log_ratio).sum(axis=1)
    base = end_e[:, -1]
    oracle = base + xlogy(1 - base.clip(0, 1), 1 - base.clip(0, 1))
    risks = {}
    for coverage in COVERAGES:
        index = np.argmax(end_x >= coverage, axis=1)
        row = np.arange(len(weights))
        e = start_e[row, index] + density[row, index] * (coverage - start_x[row, index])
        risks[coverage] = e / coverage
    return aurc, oracle, base, risks


def detection_curves(weights, present, missing, positive):
    n = len(present)
    order, starts = descending_blocks(np.r_[present, missing])
    # Zero-weight present examples that are ineligible under deployment definition A.
    query_weights = weights[:, order % n]
    eligible_pos = np.r_[positive, np.zeros(n, dtype=bool)][order]
    eligible_neg = (order >= n)
    increments_pos = np.add.reduceat(query_weights * eligible_pos, starts, axis=1, dtype=float)
    increments_neg = np.add.reduceat(query_weights * eligible_neg, starts, axis=1, dtype=float)
    cp, cn = increments_pos.cumsum(axis=1), increments_neg.cumsum(axis=1)
    positives, negatives = cp[:, -1:], cn[:, -1:]
    tpr, fpr = divide(cp, positives), divide(cn, negatives)
    delta_tpr = divide(increments_pos, positives)
    delta_fpr = divide(increments_neg, negatives)
    auroc = np.sum((tpr - 0.5 * delta_tpr) * delta_fpr, axis=1)
    precision = np.nan_to_num(divide(cp, cp + cn), nan=0.0)
    auprc = np.sum(precision * delta_tpr, axis=1)
    idx = (tpr >= 0.95 - 1e-12).argmax(axis=1)
    fpr95 = fpr[np.arange(len(weights)), idx]
    fpr95[(positives[:, 0] == 0) | (negatives[:, 0] == 0)] = np.nan
    prevalence = divide(positives[:, 0], (positives + negatives)[:, 0])
    return {"auroc": auroc, "auprc": auprc, "fpr_at_95_tpr": fpr95,
            "prevalence": prevalence, "auroc_vs_chance": auroc - 0.5,
            "auprc_vs_prevalence": auprc - prevalence}


def formula_folds(formulas):
    names, inv, sizes = np.unique(formulas, return_inverse=True, return_counts=True)
    order = np.random.default_rng(SEED).permutation(len(names))
    order = order[np.argsort(-sizes[order], kind="stable")]
    fold_sizes, assignment = np.zeros(5, dtype=int), np.empty(len(names), dtype=int)
    for group in order:
        fold = fold_sizes.argmin()
        assignment[group] = fold
        fold_sizes[fold] += sizes[group]
    return assignment[inv]


def calibrate(score, error, folds, clusters, formulas):
    decisions = {k: np.zeros(len(score), dtype=bool) for k in ("coverage_70", "risk_le_10")}
    audits = {k: [] for k in decisions}
    for fold in range(5):
        test = folds == fold
        train_score, train_error = score[~test], error[~test]
        order, starts = descending_blocks(train_score)
        ends = np.r_[starts[1:], len(order)]
        train_risks = np.cumsum(train_error[order])[ends - 1] / ends
        coverage_index = int(np.searchsorted(ends, 0.7 * len(order)))
        risk_options = np.flatnonzero(train_risks <= 0.1)
        for target, index in (("coverage_70", coverage_index),
                              ("risk_le_10", int(risk_options[-1]) if len(risk_options) else None)):
            threshold = float(train_score[order[ends[index] - 1]]) if index is not None else None
            accept = (score[test] >= threshold) if threshold is not None else np.zeros(test.sum(), bool)
            decisions[target][test] = accept
            weight = 1 / clusters.sizes[clusters.index[test]]
            outcomes = {}
            for average, w in (("Micro", np.ones(test.sum())), ("Formula-Macro", weight)):
                outcomes[average] = {
                    "coverage": float(w[accept].sum() / w.sum()),
                    "risk": float(w[accept & error[test]].sum() / w[accept].sum())
                    if accept.any() else None}
            audits[target].append({"fold": fold + 1, "threshold": threshold,
                                   "train_queries": len(order),
                                   "train_accepted": int(ends[index]) if index is not None else 0,
                                   "train_risk": float(train_risks[index]) if index is not None else None,
                                   "test_queries": int(test.sum()), "test_accepted": int(accept.sum()),
                                   "test_errors_accepted": int((accept & error[test]).sum()),
                                   "test_formulas": sorted(set(formulas[test])), **outcomes})

    results = {}
    for target, accept in decisions.items():
        improvement = {}
        for average in AVERAGES:
            w = clusters.weights(average)
            base = divide(w @ error.astype(float), w.sum(axis=1))
            risk = divide(w @ (accept & error).astype(float), w @ accept.astype(float))
            improvement[average] = summary(base - risk)
        results[target] = {
            "coverage": clusters.ratio(accept), "risk": clusters.ratio(accept & error, accept),
            "risk_drop_vs_random": improvement, "folds": audits[target],
            "test_accepted": int(accept.sum()), "test_errors_accepted": int((accept & error).sum()),
        }
    return results
