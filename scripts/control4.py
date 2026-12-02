"""Resource attribution, nested logistic stacking and calibration checks."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression

from eval_gated_fusion import GUARD, HYBRID, WEIGHTED, fusion, paired_metrics, quadrants
from phase2d_common import I, II, ILOG, INORM, IR, ITRI, J, LOG, NORM, R, TRI, confidence, packed, rank, vb

C_VALUES = (.01, .1, 1., 10.)
INCREMENTAL = {TRI: (LOG,), NORM: (LOG, TRI), ITRI: (ILOG, TRI), INORM: (ILOG, NORM, ITRI)}


def cost(name):
    independent = name.startswith("Indep-")
    stem = name.removeprefix("Indep-")
    if stem in (R, I, J, "Raman", "IR"):
        return 1, 1
    if stem in (LOG, "ProbAvg", vb.NORM):
        return (2 if independent else 1), 2
    return (3 if independent else 1), 3


def ranking(panel, boot, frozen):
    # Same fixed comparisons in both panels, plus the Phase 2A OOF comparators where frozen.
    matrices = vb.fusion_matrices(panel)
    audit = None
    if "fusion" in frozen:
        fitted, audit = fusion(panel)
        matrices.update(fitted)
    ref = frozen["fusion"]["methods"] if "fusion" in frozen else frozen["ranking"]["overall"]["methods"]
    ranks = {name: rank(scores, panel.valid, panel.truth)[0] for name, scores in matrices.items()}
    rows = {}
    parity = []
    for m, r in ranks.items():
        checkpoints, passes = cost(m)
        top1 = boot.ratio(r == 1)
        mrr = boot.ratio(1 / r)
        rows[m] = {"checkpoints": checkpoints, "passes_per_candidate": passes,
                   "hits": int((r == 1).sum()), "n": len(r), "top1": top1, "MRR": mrr,
                   "delta_vs_joint": paired_metrics(boot, ranks[J], r) if m != J else None,
                   "incremental_delta": {b: {**paired_metrics(boot, ranks[b], r),
                                             "net_hits": int((r == 1).sum() - (ranks[b] == 1).sum())}
                                         for b in INCREMENTAL.get(m, ())}}
        if m in ref:
            from phase2d_common import compare_packed

            assert rows[m]["hits"] == ref[m]["correct"]
            parity.extend(compare_packed(top1, ref[m]["metrics"]["top1"]))
            parity.extend(compare_packed(mrr, ref[m]["metrics"]["mrr"]))
    assert max(parity) < 1e-12
    if audit is not None:
        assert audit == frozen["fusion"]["oof"] or _json_form(audit) == frozen["fusion"]["oof"]
    return {"methods": rows, "phase2a_baseline_oof": audit,
            "frozen_parity_numeric_fields": len(parity), "maximum_absolute_ranking_difference": max(parity)}


def _json_form(value):
    import json

    return json.loads(json.dumps(value))


def listwise_fit(x, valid, truth, C):
    """L2-regularized conditional candidate logistic regression; no pool-constant intercept."""
    yx = x[np.arange(len(truth)), truth]
    penalty = 1 / (C * len(truth))

    def loss(w):
        z = np.where(valid, x @ w, -np.inf)
        normalizer = logsumexp(z, axis=1)
        p = np.exp(z - normalizer[:, None])
        return (np.mean(normalizer - yx @ w) + .5 * penalty * (w @ w),
                (np.einsum("ij,ijk->k", p, x) - yx.sum(axis=0)) / len(truth) + penalty * w)

    fit = minimize(loss, np.zeros(x.shape[2]), jac=True, method="BFGS", options={"gtol": 1e-8})
    assert np.max(np.abs(fit.jac)) < 1e-6, str(fit.message)
    return fit.x


def test_nll(x, valid, truth, w):
    z = np.where(valid, x @ w, -np.inf)
    return logsumexp(z, axis=1) - z[np.arange(len(truth)), truth]


def stacking(panel, boot, matrices):
    valid, truth, folds = panel.valid, panel.truth, panel.folds
    result = {}
    for label, r, i, tri in (("Shared", R, I, TRI), ("Independent", IR, II, ITRI)):
        x = np.stack((matrices[r], matrices[i], matrices[J]), axis=-1)
        scores = np.zeros(valid.shape)
        audit = []
        for outer in range(5):
            test = folds == outer
            nll = np.zeros(len(C_VALUES))
            for inner in range(5):
                if inner == outer:
                    continue
                val = folds == inner
                fit = ~(test | val)
                for k, C in enumerate(C_VALUES):
                    w = listwise_fit(x[fit], valid[fit], truth[fit], C)
                    nll[k] += test_nll(x[val], valid[val], truth[val], w).sum()
            train = ~test
            nll /= train.sum()
            C = C_VALUES[int(nll.argmin())]
            w = listwise_fit(x[train], valid[train], truth[train], C)
            scores[test] = x[test] @ w
            audit.append({"outer_fold": outer + 1, "training_queries": int(train.sum()),
                          "heldout_queries": int(test.sum()), "selected_C": C,
                          "inner_oof_mean_nll_by_C": dict(zip(map(str, C_VALUES), nll.tolist())),
                          "weights_R_I_J": w.tolist(),
                          "test_mean_nll": float(test_nll(x[test], valid[test], truth[test], w).mean())})
        rr = {m: rank(z, valid, truth)[0] for m, z in
              {"Stacking": scores, **{m: matrices[m] for m in (r, i, TRI, tri, J)}}.items()}
        ok = {m: v == 1 for m, v in rr.items()}
        comparisons = {}
        groups = quadrants(ok[r], ok[i])
        for ref in dict.fromkeys((tri, TRI, J)):
            comparisons[ref] = {"paired_delta": paired_metrics(boot, rr[ref], rr["Stacking"]),
                                "quadrants": {
                    name: {"n": int(mask.sum()), "stacking_hits": int((mask & ok["Stacking"]).sum()),
                           "reference_hits": int((mask & ok[ref]).sum()),
                           "rescued_vs_reference": int((mask & ~ok[ref] & ok["Stacking"]).sum()),
                           "harmed_vs_reference": int((mask & ok[ref] & ~ok["Stacking"]).sum())}
                    for name, mask in groups.items()}}
        result[label] = {"top1": boot.ratio(ok["Stacking"]), "MRR": boot.ratio(1 / rr["Stacking"]),
                         "hits": int(ok["Stacking"].sum()), "n": len(truth),
                         "R1_I1_flips_to_wrong": int((groups["R1_I1"] & ~ok["Stacking"]).sum()),
                         "R0_I0_rescues": int((groups["R0_I0"] & ok["Stacking"]).sum()),
                         "comparisons": comparisons, "oof": audit}
    return result


def calibration_metrics(boot, p, y):
    bins = np.minimum(np.floor(10 * p).astype(int), 9)
    residuals = (p - y)[:, None] * (bins[:, None] == np.arange(10))
    cols = np.c_[np.ones(len(p)), (p - y) ** 2, residuals]
    draws = boot.sums(cols)
    report = {"Brier": packed([d[:, 1] / d[:, 0] for d in draws]),
              "ECE_10": packed([np.abs(d[:, 2:]).sum(axis=1) / d[:, 0] for d in draws]),
              "bins": [{"bin": k, "n": int((bins == k).sum()),
                        "accuracy": float(y[bins == k].mean()) if (bins == k).any() else None,
                        "mean_confidence": float(p[bins == k].mean()) if (bins == k).any() else None}
                       for k in range(10)]}
    return report, [(d[:, 1] / d[:, 0], np.abs(d[:, 2:]).sum(axis=1) / d[:, 0]) for d in draws]


def calibration(panel, boot, matrices):
    z = matrices[TRI]
    a = confidence(z, panel.valid)
    x = np.c_[a["top_logit"], a["norm_entropy"]]
    y = rank(z, panel.valid, panel.truth)[0] == 1
    p = np.zeros(len(y))
    audit = []
    for f in range(5):
        test = panel.folds == f
        train = ~test
        mean, sd = x[train].mean(axis=0), x[train].std(axis=0)
        sd = np.where(sd > 0, sd, 1)
        xx = (x - mean) / sd
        model = LogisticRegression(C=1., solver="lbfgs", tol=1e-9, max_iter=500)
        model.fit(xx[train], y[train])
        p[test] = model.predict_proba(xx[test])[:, 1]
        audit.append({"fold": f + 1, "train_queries": int(train.sum()), "heldout_queries": int(test.sum()),
                      "weights": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
                      "mean_abs_rel": mean.tolist(), "sd_abs_rel": sd.tolist()})
    raw, raw_draws = calibration_metrics(boot, expit(x[:, 0]), y)
    cal, cal_draws = calibration_metrics(boot, p, y)
    return {"raw_sigmoid_of_pool_max": raw, "oof_logistic": cal, "oof_fits": audit,
            "calibrated_minus_raw": {m: packed([a[k] - b[k] for a, b in zip(cal_draws, raw_draws, strict=True)])
                                     for k, m in enumerate(("Brier", "ECE_10"))}}

