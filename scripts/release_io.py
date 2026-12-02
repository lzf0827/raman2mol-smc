
"""Read the portable score arrays and their frozen reference artifacts."""
import gzip
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
OUTPUT = BASE / "output"


def read_frozen(path):
    with gzip.open(DATA / (path + ".gz"), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def read_input(path):
    generated = OUTPUT / Path(path).name
    if path.startswith(("b1_phase2d/metrics", "b1_phase2e/metrics")) and generated.is_file():
        return json.loads(generated.read_text(encoding="utf-8"))
    return read_frozen(path)


def load_panels(panel_type):
    import numpy as np
    from phase2a_common import R, I, J, IR, II

    panels = {}
    for dataset in ("SDBS-259", "VB-Mols"):
        views = {}
        for view in ("full", "clean_distractor"):
            prefix = f"{dataset.lower()}_{view}"
            meta = read_frozen(prefix + "_queries.json")
            q = meta["queries"]
            sizes = [len(row) for row in meta["candidates"]]
            valid = np.arange(50) < np.array(sizes)[:, None]
            with gzip.open(DATA / (prefix + "_scores.csv.gz"),"rt", encoding="utf-8") as stream:
                values = np.loadtxt(stream, delimiter=",", skiprows=1)
            assert values.shape == (sum(sizes),10)
            z, prob = {}, {}
            for i, name in enumerate((R,I,J,IR,II)):
                z[name], prob[name] = np.zeros(valid.shape), np.zeros(valid.shape)
                z[name][valid], prob[name][valid] = values[:,i], values[:,i+5]
            views[view] = panel_type(q,z,prob,np.array(meta["truth"]),valid,
                                     np.array([x["formula"] for x in q]),np.array(meta["folds"]),
                                     meta["candidates"],meta["excluded"])
        panels[dataset] = views
    return panels
