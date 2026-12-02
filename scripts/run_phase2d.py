from concurrent.futures import ThreadPoolExecutor

import phase2d_common as p
import control1
import control2
import control3
import control4


def run():
    result = {"status": "PASS", "bootstrap": {"seed": p.stats.SEED, "SDBS-259": p.stats.B,
              "VB-Mols": p.vb.B, "unit": "formula", "interval": "paired percentile 95%",
              "conditional_on": "fixed upstream scores, fitted OOF policies and primary distractor draws"},
              "control1_2x2_decoupling": {}, "control2_end_to_end_replay": {},
              "control3_missing_bias_and_3x2": {}, "control4_fusion_and_baselines": {}, "numerical_parity": {}}
    c1, c2, c3, c4 = (result[k] for k in result if k.startswith("control"))
    sources = {p.SDBS: "b1_phase2a/metrics_phase2a.json", p.MOLS: "b1_phase2b/metrics_phase2b.json"}
    panels = p.load()
    integrate = p.dual.integrate
    with ThreadPoolExecutor(p.vb.STAT_WORKERS) as workers:
        p.dual.integrate = p.vb.parallel_draws(p.dual.integrate, workers)
        roc = p.vb.parallel_draws(control3.roc_with_fpr, workers)
        for dataset, views in panels.items():
            p.set_targets(dataset)
            frozen = p.read(sources[dataset])["panels"]
            full = views["full"]
            missing = p.missing_mask(full)
            present = p.vb.fusion_matrices(full)
            absent = p.vb.fusion_matrices(full, missing)
            assert len(full.truth) == (259 if dataset == p.SDBS else 2214)
            boot = p.bootstrap(dataset, full.formulas)
            print(f"{dataset}: {len(full.truth)} queries, {len(boot.formulas)} formula groups", flush=True)
            fold_checks = {name: p.fold_parity(panel, frozen[name]) for name, panel in views.items()}
            print("  Control 1: ranking and confidence decoupling", flush=True)
            c1[dataset], parity = control1.evaluate(full, boot, present, absent, frozen["full"])
            result["numerical_parity"][dataset] = {"frozen_metrics_artifact": sources[dataset],
                "fold_assignment_records_exact": fold_checks, "deployment": parity}
            print("  Control 2: end-to-end OOF replay", flush=True)
            c2[dataset] = control2.evaluate(full, boot, present, p.axes(full, present, full.valid),
                                          p.axes(full, absent, missing))
            print("  Control 3: matched-size missing-library controls", flush=True)
            c3[dataset] = control3.evaluate(dataset, full, roc)
            print("  Control 4: resource attribution, stacking, and calibration", flush=True)
            ranking = {name: control4.ranking(panel, p.bootstrap(dataset, panel.formulas), frozen[name])
                       for name, panel in views.items()}
            c4[dataset] = {"resource_table": ranking, "logistic_stacking": control4.stacking(full, boot, present),
                           "calibration": control4.calibration(full, boot, present)}
        c1["API × NIST"] = control1.external()
    p.dual.integrate = integrate
    return result

