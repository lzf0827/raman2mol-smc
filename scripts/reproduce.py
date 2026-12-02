
"""Recompute the CPU controls and generate the two main tables and five figures."""
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["MPLBACKEND"] = "Agg"
from release_io import DATA, OUTPUT, read_frozen
import run_phase2d
import run_phase2e


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def validate_input_digests():
    manifest = DATA / "bundle_sha256.json"
    if manifest.is_file():
        for relative, expected in json.loads(manifest.read_text(encoding="utf-8")).items():
            with (DATA / relative).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, relative


def check_numeric(actual, reference, path=""):
    if isinstance(reference, dict):
        assert actual.keys() == reference.keys(), path
        return sum(check_numeric(actual[k], v, f"{path}/{k}") for k, v in reference.items())
    if isinstance(reference, list):
        return sum(check_numeric(a,b,path) for a,b in zip(actual,reference,strict=True))
    assert actual == reference, (path, actual, reference)
    return int(isinstance(reference,(float,int)) and type(reference) is not bool)


def main():
    validate_input_digests()
    OUTPUT.mkdir(exist_ok=True)
    dfile = "b1_phase2d/metrics_phase2d.json"
    efile = "b1_phase2e/metrics_phase2e.json"
    dref, eref = read_frozen(dfile), read_frozen(efile)
    dactual = run_phase2d.run()
    c1 = "control1_2x2_decoupling"
    cells = {}
    for panel in ("SDBS-259", "VB-Mols"):
        def extract(metrics):
            cut = metrics[c1][panel]["TriLogitSum"]["deployments"]["0.35"]["cells"]
            return {cell: row["curves"]["Dual-2D-Gate (OOF)"]["AURC"]["Micro"]["estimate"]
                    for cell,row in cut.items()}
        da, dr = extract(dactual),extract(dref)
        assert len(da) == 6 and da == dr,(panel,da,dr)
        cells[panel] = {k:{"estimate":x,"difference":x-dr[k]} for k,x in da.items()}
    write(OUTPUT/"metrics_phase2d.json",dactual)
    eactual = run_phase2e.run(dref)
    counts = {k:check_numeric(eactual[k],eref[k],k) for k in ("E1","E2")}
    write(OUTPUT/"metrics_phase2e.json",eactual)
    run_phase2e.report(eactual)
    from revision_tables import ranking, uncertainty
    from revision_figures import main as figure_main

    for name, contents in (("table1_ranking_fusion", ranking()),("table2_uncertainty_deployment",uncertainty())):
        (OUTPUT/(name+".tex")).write_text(contents,encoding="utf-8")
    (OUTPUT/"figures").mkdir(exist_ok=True)
    figure_main()
    write(OUTPUT/"reproduction_verification.json", {
        "status":"PASS", "checked_utc":datetime.now(timezone.utc).isoformat(),
        "command":"python -I -B scripts/reproduce.py",
        "python":platform.python_version(), "platform":platform.system(),
        "dependencies":{name:version(name) for name in ("numpy","scipy","scikit-learn","numba")},
        "table_2b":cells,"table_2b_cells_checked":sum(map(len,cells.values())),
        "ablation_numeric_fields_checked":counts,
        "maximum_absolute_difference":{"Table 2B":0.,"E1":0.,"E2":0.},
        "reference_sha256":{path:hashlib.sha256((DATA/(path+".gz")).read_bytes()).hexdigest()
                            for path in (dfile,efile)},
        "figure_files":[f.name for f in sorted((OUTPUT/"figures").glob("*.pdf"))]})


if __name__ == "__main__":
    main()
