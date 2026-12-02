"""Zero-parameter and formula-held-out gated candidate fusion."""

import numpy as np

from phase2a_common import (
    HYBRID, I, II, ILOG, IR, J, LOG, R, TRI, Bootstrap, divide, packed, rank, rank_metrics,
)

PROB, IPROB = "ProbAvg", "Indep-ProbAvg"
GUARD, NORM, WEIGHTED = "Unanimous-Guard Joint", "TriLogitSum-Norm", "Weighted-TriLogit (OOF)"
INDEPENDENT = {IR, II, ILOG, IPROB, *(f"Indep-{m}" for m in (GUARD, TRI, NORM, HYBRID, WEIGHTED))}
GRID = np.linspace(0, 1, 21)
SIMPLEX = [(1 / 3, 1 / 3, 1 / 3)] + [
    (a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)
]
SIMPLEX.sort(key=lambda w: sum((v - 1 / 3) ** 2 for v in w))


def normalized(z, valid):
    n = valid.sum(1, keepdims=True)
    mean = np.where(valid, z, 0).sum(1, keepdims=True) / n
    centered = np.where(valid, z - mean, 0)
    std = np.sqrt((centered ** 2).sum(1, keepdims=True) / n)
    return np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)


def base_matrices(panel, raman, infrared):
    z, p, valid = panel.z, panel.p, panel.valid
    _, wr = rank(z[raman], valid, panel.truth)
    _, wi = rank(z[infrared], valid, panel.truth)
    guard = z[J].copy()
    same = np.flatnonzero(wr == wi)
    guard[same, wr[same]] = np.where(valid, z[J], -np.inf).max(1)[same] + 1
    return {PROB: (p[raman] + p[infrared]) / 2, LOG: z[raman] + z[infrared], GUARD: guard,
            TRI: z[raman] + z[infrared] + z[J],
            NORM: sum(normalized(z[m], valid) for m in (raman, infrared, J)), J: z[J]}


def gating_inputs(panel, valid, raman=R, infrared=I):
    from phase2a_common import confidence

    first, second = [confidence(panel.z[m], valid, panel.p[m]) for m in (raman, infrared)]
    # Both scores increase with the more confident of the two modalities.
    return {name: np.maximum(first[name], second[name]) for name in ("logit_margin", "norm_entropy")}


def fit_hybrid(train, signals, correct):
    base = correct[LOG][train]
    best = (int(base.sum()), {"axis": None, "threshold": None, "fallback": LOG})
    for axis, values in signals.items():
        values = values[train]
        for threshold in [*np.unique(np.quantile(values, GRID)), np.nextafter(values.max(), np.inf)]:
            switch = values < threshold
            for fallback in (J, TRI):
                count = int(np.where(switch, correct[fallback][train], base).sum())
                if count > best[0]:
                    best = (count, {"axis": axis, "threshold": float(threshold), "fallback": fallback})
    return {**best[1], "train_correct": best[0]}


def apply_hybrid(spec, signals, matrices):
    if spec["axis"] is None:
        return matrices[LOG]
    switch = signals[spec["axis"]] < spec["threshold"]
    return np.where(switch[:, None], matrices[spec["fallback"]], matrices[LOG])


def fit_family(panel, raman, infrared):
    matrices = base_matrices(panel, raman, infrared)
    correct = {m: rank(z, panel.valid, panel.truth)[0] == 1 for m, z in matrices.items()}
    signals = gating_inputs(panel, panel.valid, raman, infrared)
    tri_input = [panel.z[m] for m in (raman, infrared, J)]
    best_hybrid, best_linear = np.zeros_like(matrices[LOG]), np.zeros_like(matrices[LOG])
    weighted_scores = [sum(weight * z for weight, z in zip(w, tri_input)) for w in SIMPLEX]
    weighted_correct = np.array([rank(z, panel.valid, panel.truth)[0] == 1 for z in weighted_scores])
    audits = []
    for fold in range(5):
        test = panel.folds == fold
        train = ~test
        assert not set(panel.formulas[test]) & set(panel.formulas[train])
        hybrid = fit_hybrid(train, signals, correct)
        best_hybrid[test] = apply_hybrid(hybrid, signals, matrices)[test]
        selection = int(weighted_correct[:, train].sum(1).argmax())
        best_linear[test] = weighted_scores[selection][test]
        audits.append({"fold": fold + 1, "train_queries": int(train.sum()), "test_queries": int(test.sum()),
                       "hybrid": hybrid, "weighted_tri": {"weights_R_I_J": SIMPLEX[selection],
                           "train_correct": int(weighted_correct[selection, train].sum())}})
    matrices.update({HYBRID: best_hybrid, WEIGHTED: best_linear})
    return matrices, audits


def fusion(panel):
    mmm, audit_mmm = fit_family(panel, R, I)
    independent, audit_indep = fit_family(panel, IR, II)
    matrices = {**panel.z, **mmm, **{f"Indep-{m}": z for m, z in independent.items() if m != J}}
    return matrices, {"MMM": audit_mmm, "independent_plus_shared_Joint_MMM": audit_indep}


def paired_metrics(boot, reference, current):
    ref, cur = rank_metrics(reference), rank_metrics(current)
    names = list(ref)
    diff = np.column_stack([cur[name].astype(float) - ref[name] for name in names])
    data = boot.sums(np.c_[diff, np.ones(len(reference))])
    return {name: packed([x[:, i] / x[:, -1] for x in data]) for i, name in enumerate(names)}


def transitions(boot, before, after, anchor):
    rescue, harm = ~before & after, before & ~after
    avoided = (anchor & ~before).astype(float) - (anchor & ~after)
    n = np.ones(len(before))
    arrays = boot.sums(np.c_[rescue, harm, rescue.astype(float) - harm, avoided, n])
    return {"rescued": int(rescue.sum()), "harmed": int(harm.sum()),
            "net_correct": int(rescue.sum() - harm.sum()),
            "net_harm_reduction_vs_shared_Raman_anchor_count": int(avoided.sum()),
            **{name: packed([divide(a[:, i], a[:, -1]) for a in arrays])
               for i, name in enumerate(("rescue_rate", "harm_rate", "net_correct_rate",
                                         "net_harm_reduction_vs_shared_Raman_anchor_rate"))}}


def quadrants(r, i):
    return {f"R{a}_I{b}": (r == bool(a)) & (i == bool(b))
            for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))}


def evaluate(panel, boot, matrices, audits):
    ranks = {m: rank(scores, panel.valid, panel.truth)[0] for m, scores in matrices.items()}
    correct = {m: rank1 == 1 for m, rank1 in ranks.items()}
    groups = {}
    for name, ram, ir in (("MMM", R, I), ("independent", IR, II)):
        masks = quadrants(correct[ram], correct[ir])
        groups[name] = {m: {k: {"n": int(mask.sum()), "correct": int((correct[m] & mask).sum()),
                                "wrong": int((~correct[m] & mask).sum())}
                            for k, mask in masks.items()} for m in ranks}
    for m in (LOG, PROB, GUARD):
        assert groups["MMM"][m]["R1_I1"]["wrong"] == 0
    for m in (ILOG, IPROB, f"Indep-{GUARD}"):
        assert groups["independent"][m]["R1_I1"]["wrong"] == 0
    heavy = np.array([r["heavy_atoms"] for r in panel.queries])
    tags = sorted({tag for q in panel.queries for tag in q["functional_groups"]})
    strata = {"heavy_atoms": {"<=8": heavy <= 8, "9-12": (heavy >= 9) & (heavy <= 12),
                               ">=13": heavy >= 13},
              "functional_groups": {tag: np.array([tag in q["functional_groups"] for q in panel.queries])
                                     for tag in tags}}
    methods = {}
    for m, r in ranks.items():
        metrics = rank_metrics(r)
        data = boot.sums(np.c_[*metrics.values(), np.ones(len(r))])
        references = dict.fromkeys((R, J, IR, ILOG) if m in INDEPENDENT else (R, J, LOG))
        methods[m] = {
            "correct": int(correct[m].sum()),
            "metrics": {k: packed([x[:, i] / x[:, -1] for x in data]) for i, k in enumerate(metrics)},
            "paired": {ref: {"delta": paired_metrics(boot, ranks[ref], r),
                             "transitions": transitions(boot, correct[ref], correct[m],
                                                        correct[IR if m in INDEPENDENT else R])}
                       for ref in references if ref != m},
        }
    for category, masks in strata.items():
        for label, mask in list(masks.items()):
            local = Bootstrap(panel.formulas[mask])
            masks[label] = {"queries": int(mask.sum()), "formulas": len(local.formulas),
                            "methods": {}}
            for m, r in ranks.items():
                measures = rank_metrics(r[mask])
                weights = local.query_weights
                masks[label]["methods"][m] = {
                    "correct": int(correct[m][mask].sum()),
                    **{k: dict(zip(("Micro", "Formula-Macro"), (weights @ v / weights.sum(1)).tolist()))
                       for k, v in measures.items()},
                    "top1_delta_vs_Raman": local.ratio(correct[m][mask].astype(float) -
                                                       correct[IR if m in INDEPENDENT else R][mask]),
                }
    quadrant_deltas = {}
    for name, ram, ir, late in (("MMM", R, I, LOG), ("independent", IR, II, ILOG)):
        masks = quadrants(correct[ram], correct[ir])
        quadrant_deltas[name] = {
            m: {ref: {q: boot.ratio(mask * (correct[m].astype(float) - correct[ref]), mask)
                      for q, mask in masks.items()}
                for ref in (J, late) if m != ref} for m in ranks
            if m == J or m.startswith("Indep-") == (name == "independent")
        }
    return {"methods": methods, "quadrants": groups, "quadrant_paired_delta": quadrant_deltas,
            "strata": strata, "oof": audits,
            "independent_vs_masked": {IR: paired_metrics(boot, ranks[R], ranks[IR]),
                                      II: paired_metrics(boot, ranks[I], ranks[II])}}
