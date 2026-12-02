"""Matched-size removal controls and complete confidence-signal comparisons."""

from collections import defaultdict
from dataclasses import replace
from itertools import combinations

import numpy as np
from numba import njit

from eval_gated_fusion import GUARD, base_matrices
from phase2d_common import (
    CLOSED_METRICS, I, II, IR, J, LOG, R, TRI, MOLS, axes, bootstrap, curves,
    dual, missing_mask, pack_curve, paired_curve, rank, read, vb,
)

SIGNALS = ("norm_entropy", "logit_margin", "top_logit")
OPEN_METRICS = ("AUROC", "FPR@95%TPR")
SEEDS = (624, 625, 626, 627, 628)
MECHANICAL = (R, I, J, LOG, TRI)


@njit(cache=False)
def roc_with_fpr(counts, groups, pos, neg, ends):
    """Frozen tie-block ROC with first completed block reaching 95% TPR."""
    result = np.full((len(counts), 2), np.nan)
    for draw in range(len(counts)):
        total = 0.
        for i in range(len(groups)):
            total += counts[draw, groups[i]] * pos[i]
        if total <= 0:
            continue
        tp, fp, area, fpr95 = 0., 0., 0., -1.
        start = 0
        for end in ends:
            dp, dn = 0., 0.
            for i in range(start, end):
                w = counts[draw, groups[i]]
                dp += w * pos[i]
                dn += w * neg[i]
            start = end
            area += (tp + .5 * dp) * dn
            tp += dp
            fp += dn
            if fpr95 < 0 and tp / total >= .95 - 1e-12:
                fpr95 = fp
        if fp > 0:
            result[draw, 0] = area / (tp * fp)
            result[draw, 1] = fpr95 / fp
    return result


def open_curves(present, absent, boot, kernel, point_only=False):
    n = len(boot.inverse)
    counts = boot.counts[:1] if point_only else boot.counts
    curves = {}
    for signal in SIGNALS:
        order, ends = dual.order_blocks(np.r_[present[signal], absent[signal]])
        groups = np.tile(boot.inverse, 2)[order]
        curves[signal] = [kernel(counts, groups, np.r_[w, np.zeros(n)][order],
                                 np.r_[np.zeros(n), w][order], ends) for w in boot.query_weights]
    return curves


def table(arrays, metrics, pair_order):
    return {"signals": {s: pack_curve(a, metrics) for s, a in arrays.items()},
            "paired": {f"{a} minus {b}": paired_curve(arrays[a], arrays[b], metrics)
                       for a, b in combinations(pair_order, 2)}}


def pool_scores(panel, valid):
    # Normalized scores and conditional guards are recomputed from the observed candidates.
    matrices = vb.fusion_matrices(panel, None if valid is panel.valid else valid)
    observed = replace(panel, valid=valid)
    for prefix, r, i in (("", R, I), ("Indep-", IR, II)):
        label = prefix + GUARD
        if label not in matrices:
            matrices[label] = base_matrices(observed, r, i)[GUARD]
    return matrices


def distractor_drop(panel, seed):
    mask = panel.valid.copy()
    rng = np.random.default_rng(seed)
    drop = np.array([rng.integers(k - 1) for k in mask.sum(axis=1)])
    drop += drop >= panel.truth
    mask[np.arange(len(drop)), drop] = False
    assert np.all(mask[np.arange(len(drop)), panel.truth])
    return mask, drop


def subset(axes, mask):
    return {k: axes[k][mask] for k in SIGNALS}


def by_subgroup(dataset, panel, keeps, present, absent, dropped, matrices, kernel):
    n, output = len(panel.truth), {}
    for name, keep in keeps.items():
        if not keep.any():
            output[name] = {"n": 0, "formulas": 0}
            continue
        boot = bootstrap(dataset, panel.formulas[keep])
        unit = {"n": int(keep.sum()), "formulas": len(boot.formulas), "methods": {}}
        for method in present:
            error = rank(matrices[method], panel.valid, panel.truth)[0] != 1
            a, b, c = [subset(data[method], keep) for data in (present, absent, dropped)]
            closed = curves(a, error[keep], np.ones(keep.sum()), boot)
            mouth = open_curves(a, b, boot, kernel)
            matched = open_curves(c, b, boot, kernel)
            unit["methods"][method] = {
                "closed_set_error_ranking": table(closed, CLOSED_METRICS, SIGNALS),
                "Mouth_B": table(mouth, OPEN_METRICS, SIGNALS[::-1]),
                "matched_size_3A": table(matched, OPEN_METRICS, SIGNALS[::-1]),
                "matched_minus_Mouth_B": {s: paired_curve(matched[s], mouth[s], OPEN_METRICS)
                                          for s in SIGNALS},
            }
        output[name] = unit
        assert len(keep) == n
    return output


def mechanical(dataset, panel, matrices, present, absent, dropped, kernel):
    size = panel.valid.sum(axis=1)
    masks = {"K=2": size == 2, "K=3–10": (size >= 3) & (size <= 10),
             "K=11–30": (size >= 11) & (size <= 30), "K=31–50": size >= 31,
             "K>=3": size >= 3}
    result = {}
    for method in MECHANICAL:
        hit = rank(matrices[method], panel.valid, panel.truth)[0] == 1
        a, b, c = (v[method] for v in (present, absent, dropped))
        assert np.array_equal(a["top_logit"][~hit], b["top_logit"][~hit])
        assert np.all(b["top_logit"][hit] <= a["top_logit"][hit])
        assert np.all(b["norm_entropy"][size == 2] == 0) and np.all(c["norm_entropy"][size == 2] == 0)
        groups = {"all": np.ones(len(size), bool), "original_hit": hit, "original_miss": ~hit, **masks,
                  **{f"original_{label}; {k}": h & mask for label, h in (("hit", hit), ("miss", ~hit))
                     for k, mask in masks.items() if k != "K>=3"}}
        rows = {}
        for label, keep in groups.items():
            row = {"n": int(keep.sum()), "formulas": len(np.unique(panel.formulas[keep]))}
            if keep.any():
                boot = bootstrap(dataset, panel.formulas[keep])
                aa, bb, cc = (subset(inputs, keep) for inputs in (a, b, c))
                mouth = open_curves(aa, bb, boot, kernel, point_only=True)
                matched = open_curves(cc, bb, boot, kernel, point_only=True)
                if label.startswith("original_miss"):
                    np.testing.assert_allclose([x[0, 0] for x in mouth["top_logit"]], .5, atol=1e-12)
                gap = aa["top_logit"] - bb["top_logit"]
                row.update({"top_logit_drops": int((gap > 0).sum()),
                            "top_logit_unchanged": int((gap == 0).sum()),
                            "Mouth_B": point_values(mouth), "matched_size_3A": point_values(matched)})
            rows[label] = row
        result[method] = rows
    return result


def point_values(curves):
    from phase2d_common import AVERAGES

    return {s: {avg: {name: float(v[0, i]) for i, name in enumerate(OPEN_METRICS)}
                for avg, v in zip(AVERAGES, a, strict=True)} for s, a in curves.items()}


def replacements(dataset, panel):
    candidates = defaultdict(set)
    if dataset == MOLS:
        frozen = read("b1_phase2b/panel_mols_stratified.json")
        for formula, rows in frozen["pools"].items():
            candidates[formula].update(row["candidate_id"] for row in rows)
        evidence = {"source": "b1_phase2b/panel_mols_stratified.json",
                    "formula_pools_at_cap": sum(len(s) == 50 for s in candidates.values()),
                    "uncapped_per_formula_candidates_available_in_panel": False}
    else:
        frozen = read("b1_step1/panel_full_sdbs_pubchem50.json")
        selected_cids = defaultdict(set)
        for row in frozen["candidates"]:
            candidates[row["formula"]].add(row["structure_id"])
            if row["cid"] is not None:
                selected_cids[row["formula"]].add(row["cid"])
        recalled, properties = defaultdict(set), defaultdict(set)
        for response in read("b1_step1/pubchem_cache_full.json")["responses"].values():
            for item in response["body"].get("PropertyTable", {}).get("Properties", []):
                properties[item["MolecularFormula"]].add(item["CID"])
        for formula, selected in selected_cids.items():
            recalled[formula] = properties[formula] - selected
        evidence = {
            "source": "b1_step1/pubchem_cache_full.json",
            "formula_pools_at_cap": sum(len(s) == 50 for s in candidates.values()),
            "cache_property_cids_outside_selected_pool_before_eligibility": sum(map(len, recalled.values())),
            "formulas_with_cached_property_cids_outside_pool": sum(bool(x) for x in recalled.values()),
            "known_eligible_extra_cids_in_inherited_formula_audits": sum(
                group.get("pubchem_usable_unique_additions", group["pubchem_added"]) - group["pubchem_added"]
                for formula, group in frozen["groups"].items() if formula in candidates),
        }
    # Both receipt-verified loaders enforce exact equality of CSV pair keys and frozen manifests.
    extras = [len(candidates[f] - set(ids)) for f, ids in zip(panel.formulas, panel.candidates, strict=True)]
    assert not any(extras)
    return {**evidence, "frozen_score_rows_checked": int(panel.valid.sum()),
            "extra_scored_query_candidate_pairs": int(sum(extras)), "replacement_available": False}


def evaluate(dataset, panel, kernel):
    present = pool_scores(panel, panel.valid)
    absent_mask = missing_mask(panel)
    absent = axes(panel, pool_scores(panel, absent_mask), absent_mask)
    intact = axes(panel, present, panel.valid)
    primary, drops = distractor_drop(panel, SEEDS[0])
    assert np.array_equal(primary.sum(axis=1), absent_mask.sum(axis=1))
    dropped = axes(panel, pool_scores(panel, primary), primary)
    fits = {"full": np.ones(len(panel.truth), bool)}
    if dataset == MOLS:
        fits.update(vb.size_masks(panel))
    print(f"    {len(intact)} paths, {len(fits)} panel/strata views", flush=True)
    matrix = by_subgroup(dataset, panel, fits, intact, absent, dropped, present, kernel)
    subgroups = mechanical(dataset, panel, present, intact, absent, dropped, kernel)
    boot = bootstrap(dataset, panel.formulas)
    stability = {}
    for seed in SEEDS:
        mask, choices = distractor_drop(panel, seed)
        a = dropped if seed == SEEDS[0] else axes(panel, pool_scores(panel, mask), mask)
        stability[str(seed)] = {name: point_values(open_curves(a[name], absent[name], boot, kernel,
                                                               point_only=True)) for name in a}
    return {"matched_size_primary_seed": SEEDS[0], "stability_seeds": stability, "matrix": matrix,
            "mechanical_strata": subgroups, "constant_size_K_replacement": replacements(dataset, panel),
            "query_ids": [q["structure_id"] for q in panel.queries],
            "primary_dropped_candidate_ids": [ids[idx] for ids, idx in zip(panel.candidates, drops, strict=True)]}

