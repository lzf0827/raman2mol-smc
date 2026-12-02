"""Frozen panel validation, deterministic ranks and paired cluster statistics."""

import sys
from collections import defaultdict
from dataclasses import dataclass

sys.dont_write_bytecode = True

import numpy as np
from scipy.special import expit, softmax, xlogy

from b1_statistics import AVERAGES, B, SEED, divide, formula_folds, summary

R, I, J = "Raman-only", "IR-only", "Joint MMM"
IR, II = "Indep-Raman", "Indep-IR"
LOG, TRI, HYBRID = "LogitSum", "TriLogitSum", "Confidence-Gated Hybrid (OOF)"
ILOG = "Indep-LogitSum"
AXES = ("norm_entropy", "logit_margin", "prob_margin", "top_logit")
MIN = "Dual-MinRank (OOF)"
METRICS = ("top1", "top3", "top5", "mrr")


@dataclass
class Panel:
    queries: list
    z: dict
    p: dict
    truth: np.ndarray
    valid: np.ndarray
    formulas: np.ndarray
    folds: np.ndarray
    candidates: list
    excluded: list


def rank(scores, valid, truth):
    order = np.argsort(-np.where(valid, scores, -np.inf), axis=1, kind="stable")
    return (order == truth[:, None]).argmax(axis=1) + 1, order[:, 0]


def rank_metrics(ranks):
    return dict(zip(METRICS, (ranks == 1, ranks <= 3, ranks <= 5, 1 / ranks), strict=True))


def confidence(matrix, valid, probability=None):
    if probability is None:
        probability = expit(matrix)
    z = np.where(valid, matrix, -np.inf)
    order = np.argsort(-z, axis=1, kind="stable")[:, :2]
    first, second = np.take_along_axis(z, order, 1).T
    p1, p2 = np.take_along_axis(probability, order, 1).T
    multiple = valid.sum(axis=1) > 1
    q = softmax(z, axis=1)
    # Confidence increases with -entropy. Singleton pools have zero entropy and margins.
    neg_entropy = xlogy(q, q).sum(axis=1) / np.log(np.maximum(valid.sum(axis=1), 2))
    return {"norm_entropy": np.minimum(neg_entropy, 0), "logit_margin": np.where(multiple, first - second, 0),
            "prob_margin": np.where(multiple, p1 - p2, 0), "top_logit": first}


def ecdf(reference, values, weights=None):
    order = np.argsort(reference, kind="stable")
    cumulative = (np.arange(len(order) + 1) if weights is None
                  else np.r_[0, np.cumsum(weights[order])])
    return cumulative[np.searchsorted(reference[order], values, side="right")] / cumulative[-1]


class Bootstrap:
    """One set of paired formula draws per panel, with group multiplicity retained."""

    def __init__(self, formulas):
        self.formulas, self.inverse, self.sizes = np.unique(formulas, return_inverse=True,
                                                           return_counts=True)
        g = len(self.formulas)
        self.counts = np.ones((B + 1, g), dtype=np.int16)
        self.counts[1:] = 0
        draws = np.random.default_rng(SEED).integers(g, size=(B, g))
        np.add.at(self.counts, (np.arange(1, B + 1)[:, None], draws), 1)
        self.query_weights = np.stack((np.ones(len(formulas)), 1 / self.sizes[self.inverse]))
        self.matrix = self.counts.astype(float)

    def sums(self, values):
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            array = array[:, None]
        by_formula = np.zeros((len(self.formulas), array.shape[1]))
        np.add.at(by_formula, self.inverse, array)
        return [self.matrix @ by_formula, self.matrix @ (by_formula / self.sizes[:, None])]

    def ratio(self, values, denominator=None):
        if denominator is None:
            denominator = np.ones(len(self.inverse))
        return packed([divide(x[:, 0], x[:, 1])
                       for x in self.sums(np.column_stack((values, denominator)))])


def packed(values):
    outcomes = {}
    for avg, v in zip(AVERAGES, values, strict=True):
        item = summary(v)
        item["marker"] = "✓" if item["CI_EXCLUDES_ZERO"] else ""
        outcomes[avg] = item
    return outcomes


