"""Frozen loaders and shared Phase 2D evaluation utilities."""

import json
import os
import sys
from pathlib import Path

from release_io import DATA as ROOT, OUTPUT as OUT, read_input, load_panels
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

import b1_statistics as stats
import eval_dual_axis_abstention as dual
import eval_selective_ir as selective
import phase2a_common as common
import evaluate_phase2b as vb
from eval_gated_fusion import normalized
from phase2a_common import I, II, ILOG, IR, J, LOG, MIN, R, TRI, confidence, packed, rank

LINEAR, GATE = dual.LINEAR, dual.GATE
GATES = (MIN, LINEAR, GATE)
NORM = vb.TRINORM
ITRI, INORM = "Indep-" + TRI, "Indep-" + NORM
AVERAGES = common.AVERAGES
CLOSED_METRICS = ("AURC", "E-AURC", "Risk@70")
SDBS, MOLS = "SDBS-259", "VB-Mols"


read = read_input


def load():
    return load_panels(common.Panel)


def bootstrap(dataset, formulas):
    common.B = 10_000 if dataset == SDBS else vb.B
    return common.Bootstrap(formulas)


def set_targets(dataset):
    dual.TARGETS = {"coverage_70": .70, **({"risk_le_15": .15, "risk_le_10": .10}
                    if dataset == SDBS else {"risk_le_10": .10, "risk_le_05": .05})}


def missing_mask(panel):
    present = panel.valid.copy()
    present[np.arange(len(panel.truth)), panel.truth] = False
    return present


def axes(panel, matrices, valid):
    return {name: confidence(values, valid, panel.p.get(name)) for name, values in matrices.items()}


def concatenate_states(present, absent):
    return np.concatenate((present, absent), axis=0)


def fold_parity(panel, frozen):
    records = frozen.get("fold_assignment", frozen.get("fold_assignments"))
    actual = [(q["structure_id"], q["formula"], int(f) + 1, len(pool))
              for q, f, pool in zip(panel.queries, panel.folds, panel.candidates, strict=True)]
    expected = [(r["query_id"], r["formula"], r["fold"], r["pool_size"]) for r in records]
    assert actual == expected
    assert all(not set(panel.formulas[panel.folds == f]) & set(panel.formulas[panel.folds != f])
               for f in range(5))
    return len(actual)


def curves(scores, errors, masses, boot):
    return {k: dual.integrate_scores(v, errors, masses, boot) for k, v in scores.items()}


def pack_curve(arrays, metrics=(*CLOSED_METRICS, "base_risk")):
    return {m: packed([a[:, idx] for a in arrays]) for idx, m in enumerate(metrics)}


def paired_curve(a, b, metrics):
    return pack_curve([x - y for x, y in zip(a, b, strict=True)], metrics)


def areas_delta(a, b):
    return packed([x[:, 0] - y[:, 0] for x, y in zip(a, b, strict=True)])


def ratio_columns(boot, numerators, denominator=None):
    if denominator is None:
        denominator = np.ones(len(boot.inverse))
    data = boot.sums(np.column_stack([*numerators.values(), denominator]))
    return {key: packed([stats.divide(a[:, i], a[:, -1]) for a in data])
            for i, key in enumerate(numerators)}


def scalar_rules(scores, err, masses):
    order, ends = dual.order_blocks(scores)
    mass = np.cumsum(masses[order])[ends - 1]
    error = np.cumsum((masses * err)[order])[ends - 1]
    cov = mass / mass[-1]
    risk = stats.divide(error, mass)
    result = {}
    for name, threshold in dual.TARGETS.items():
        selected = np.flatnonzero(cov >= threshold - 1e-12 if name == "coverage_70"
                                  else risk <= threshold + 1e-12)
        idx = (selected[0] if name == "coverage_70" else selected[-1]) if len(selected) else None
        result[name] = {"threshold": None if idx is None else float(scores[order[ends[idx] - 1]]),
                        "train_coverage": 0. if idx is None else float(cov[idx]),
                        "train_risk": None if idx is None else float(risk[idx])}
    return result


def apply_rules(decisions, test, scores, rules):
    for name, rule in rules.items():
        threshold = rule["threshold"]
        if threshold is not None:
            decisions[name][test] = scores[test] >= threshold


def operating(boot, folds, masses, errors, decisions):
    n = len(folds)
    state_count = len(masses) // n
    missing = np.tile(np.repeat([False, True], n), state_count // 2)
    result = {}
    for name, accepted in decisions.items():
        use = masses * accepted
        weighted_err = use * errors
        cov = use.reshape(-1, n).sum(axis=0)
        inp = (weighted_err * ~missing).reshape(-1, n).sum(axis=0)
        out = (weighted_err * missing).reshape(-1, n).sum(axis=0)
        total = inp + out
        risk = ratio_columns(boot, {"risk": total, "in_pool_misrank_contribution": inp,
                                    "missing_false_accept_contribution": out}, cov)
        row = {**risk, "coverage": boot.ratio(cov), "per_fold": []}
        for f in range(5):
            keep = folds == f
            row["per_fold"].append({"fold": f + 1, **{
                avg: {"coverage": float(w[keep] @ cov[keep] / w[keep].sum()),
                      "risk": float(w[keep] @ total[keep] / (w[keep] @ cov[keep]))
                      if np.any(cov[keep] > 0) else None}
                for avg, w in zip(AVERAGES, boot.query_weights, strict=True)}})
        if name.startswith("risk"):
            upper = dual.TARGETS[name]
            row["folds_met"] = {avg: sum(f[avg]["risk"] is not None and f[avg]["risk"] <= upper + 1e-12
                                         for f in row["per_fold"]) for avg in AVERAGES}
        result[name] = row
    return result


def compare_packed(actual, expected):
    diffs = []
    for avg in AVERAGES:
        a, e = actual[avg], expected[avg]
        assert a["valid_bootstrap_draws"] == e["valid_bootstrap_draws"]
        for x, y in ((a["estimate"], e["estimate"]), *zip(a["ci95"] or [], e["ci95"] or [], strict=True)):
            if x is None or y is None:
                assert x is y
            else:
                diffs.append(abs(x - y))
    return diffs

