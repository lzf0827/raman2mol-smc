
"""Re-score the frozen candidate manifests with locally downloaded publisher assets."""
import argparse
import csv
import gc
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tarfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import lmdb
import numpy as np
from release_io import DATA, read_frozen

KEY = "inchi_key_connectivity"
SMILES = "candidate_kekule_smiles"
MODES = ("raman", "ir")
GRID = np.linspace(400, 4000, 1024)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def database(base, manifest, family, split, contexts):
    path = base / family / f"{family}_{split}.lmdb"
    require_hash(path, manifest["vibench_files"][family][split]["sha256"])
    env = contexts.enter_context(lmdb.open(str(path), subdir=False, readonly=True,
                                           lock=False, readahead=False))
    return contexts.enter_context(env.begin())


def record(transaction, key):
    raw = transaction.get(str(key).encode("ascii"))
    if raw is None:
        raise KeyError(key)
    return pickle.loads(raw)


def panels(family, base, manifest):
    source = ("b1_step1/panel_full_sdbs_pubchem50.json" if family == "sdbs"
              else "b1_phase2b/panel_mols_stratified.json")
    panel = read_frozen(source)
    pools = defaultdict(list)
    if family == "sdbs":
        for c in panel["candidates"]:
            pools[c["formula"]].append({"candidate_id":c["structure_id"], SMILES:c[SMILES]})
    else:
        pools.update(panel["pools"])
    pairs, spectra = [], {}
    with ExitStack() as contexts:
        tx = database(base, manifest, family, "test", contexts)
        for q in panel["queries"]:
            qid = q["structure_id"]
            inp = record(tx,q["orig_lmdb_key"])
            spectra[qid] = {mode: inp[mode] for mode in MODES}
            for mode in MODES:
                v = np.array(inp[mode],dtype="<f8",order="C",copy=True)
                v[v == 0] = 0.
                assert hashlib.sha256(v.tobytes()).hexdigest() == q[f"{mode}_sha256"],qid
            for c in pools[q["formula"]]:
                pairs.append({"query_id":qid, "candidate_id":c["candidate_id"], SMILES:c[SMILES]})
    return pairs, spectra


def resample(x, y):
    order = np.argsort(x)
    x, y = x[order], y[order]
    assert np.all(np.diff(x) > 0)
    valid = (x[0] <= GRID) & (GRID <= x[-1])
    z = np.zeros(len(GRID),dtype=np.float32)
    interpolated = np.interp(GRID[valid], x, y)
    z[valid] = (interpolated-interpolated.min())/np.ptp(interpolated)
    return z


def normalize_label(raw):
    return "".join(raw.casefold().replace("dimethylformahide","dimethylformamide").split())


def external_inputs(vibench, api, eth, manifest):
    p = read_frozen("b1_phase2c/external_panel.json")
    labels = read_frozen("b1_phase2c/api_labels.json")
    source = manifest["external_sources"]
    require_hash(api,source["assets/api/raman_spectra_api_compounds.csv.receipt.json"]["sha256"])
    require_hash(eth,source["assets/eth14/pub_data.tgz.receipt.json"]["sha256"])
    with api.open(encoding="utf-8-sig",newline="") as stream:
        reader = csv.reader(stream)
        first = next(reader)
        assert first[-1] == "label"
        x = np.array(first[:-1],dtype=float)
        raw = defaultdict(list)
        for row in reader:
            raw[normalize_label(row[-1])].append(np.array(row[:-1],dtype=float))
    grouped = defaultdict(list)
    for label in labels:
        if KEY in label:
            grouped[label[KEY]].extend(raw[normalize_label(label["name"])])
    files = {q["spectral_meta"][m]["path"].split("/experimental/",1)[1]:
             q["spectral_meta"][m]["sha256"]
             for q in p["queries"] if q["source"]=="ETH-14" for m in MODES}
    traces = {}
    # Read only the exact named regular files. No archive paths are written to disk.
    with tarfile.open(eth,"r|gz") as archive:
        for row in archive:
            if not row.isfile() or row.name not in files:
                continue
            blob = archive.extractfile(row).read()
            assert hashlib.sha256(blob).hexdigest() == files[row.name],row.name
            traces[row.name] = resample(*np.loadtxt(blob.splitlines()).T)
            if traces.keys() == files.keys():
                break
    results = {}
    with ExitStack() as contexts:
        txs = {split:database(vibench,manifest,"nist",split,contexts)
               for split in ("train","eval","test")}
        for q in p["queries"]:
            if q["source"]=="ETH-14":
                inp={m:traces[q["spectral_meta"][m]["path"].split("/experimental/",1)[1]] for m in MODES}
            else:
                pair = q["nist"]
                ir = np.asarray(record(txs[pair["split"]],pair["key"])["ir"])
                assert hashlib.sha256(ir.astype("<f8").tobytes()).hexdigest() == pair["array_sha256"]
                values = grouped[q[KEY]]
                raman = (np.mean(values,axis=0) if q["variant"]=="mean" else
                         values[int(q["id"].rsplit("-R",1)[1])] if q["variant"]=="repeat" else
                         np.median(values,axis=0))
                inp = {"raman":resample(x,raman),"ir":ir.astype(np.float32)}
            results[q["id"]] = inp
    return p,results


def external_scores(scorer, panel, spectra, batch, cached_group):
    groups = defaultdict(list)
    for i,q in enumerate(panel["queries"]):
        groups[q[KEY]].append((i,q["id"]))
    output = {m:np.zeros((len(panel["queries"]),50,4),dtype=np.float32) for m in scorer.outputs}
    for key,rows in groups.items():
        ix, ids = zip(*rows)
        candidates = panel["pools"][key]["candidates"]
        for mode in scorer.outputs:
            output[mode][list(ix),:len(candidates)] = cached_group(
                scorer,mode,[spectra[qid] for qid in ids],candidates,batch)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",choices=("sdbs","mols","external"),required=True)
    for name in ("repo","vibench","weights","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--api",type=Path)
    parser.add_argument("--eth",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int)
    args=parser.parse_args()
    manifest=json.loads((DATA/"upstream_sources.json").read_text(encoding="utf-8"))
    repo=args.repo.resolve()
    assert subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip() == manifest["commit"]
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    sys.path.append(str(repo))
    import torch
    from upstream_matching import Scorer, cached_group
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    family = "mols" if args.panel=="mols" else "sdbs"
    external = args.panel=="external"
    batch = args.batch or (64 if external else 128)
    assert batch > 0
    if external:
        if args.api is None or args.eth is None:
            parser.error("--panel external needs --api and --eth")
        panel,spectra = external_inputs(args.vibench,args.api,args.eth,manifest)
    else:
        pairs,spectra = panels(family,args.vibench,manifest)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,w in manifest["checkpoints"][family].items():
        path = args.weights / w["file"]
        require_hash(path,w["sha256"])
        scorer = Scorer(name,{**w,"path":str(path)},args.device,repo)
        if external:
            scores=external_scores(scorer,panel,spectra,batch,cached_group)
            np.savez_compressed(args.output/f"scores_{name}.npz",**scores)
        else:
            scores,_=scorer.score(pairs,spectra,batch,progress=True)
            with (args.output/f"{args.panel}_{name}.csv").open("w",newline="",encoding="utf-8") as handle:
                writer=csv.writer(handle)
                writer.writerow(["query_id","candidate_id",*[f"{m}_{col}" for m in scores
                                                            for col in ("logit","prob","class0","class1")]])
                writer.writerows([r["query_id"],r["candidate_id"],*[z for v in scores.values() for z in v[i]]]
                                 for i,r in enumerate(pairs))
        del scorer
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
