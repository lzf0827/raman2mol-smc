# Decoupling Ranking and Abstention in Formula-Constrained Raman–IR Retrieval

**Author:** Zhuofan Li (Independent Researcher, `lzf379518739@gmail.com`)  
**Repository:** https://github.com/lzf0827/raman2mol-smc  
**Zenodo Archive:** https://doi.org/10.5281/zenodo.24754479

The release contains derived model scores, frozen candidate and formula-fold manifests, analysis code, and numerical reference results. The published tables report the SDBS-259 and VB-Mols panels.

## Track 1 · CPU reproduction from frozen scores

Use Python 3.11.9 and install the pinned requirements from the bundle root. A virtual environment is recommended. The analysis command runs without network access and needs no GPU, checkpoints, or raw spectra.

```sh
python -m pip install -r requirements.txt
python -I -B scripts/reproduce.py
```

The command writes `output/metrics_phase2d.json`, `output/metrics_phase2e.json`, `output/phase2e_report.md`, Tables 1–2 as LaTeX, and Figures 1b–c and 2–5 as PDF and PNG. It reuses frozen retrospective acquisition, external-panel diagnostics, and agreement data for the relevant plots. For optional Figure 1a, set `PAPER_SDBS_LMDB` to a local verified ViBench `sdbs/sdbs_test.lmdb` before running the same command. The input and generated-artifact checks are recorded in `output/reproduction_verification.json`.

The score CSVs are gzip-compressed. Each numeric row corresponds to the next candidate in the companion `*_queries.json.gz` query and candidate order. Columns contain five binary match log-odds followed by their five softmax probabilities. `truth` is a zero-based position in each pool. `folds` is a zero-based formula-fold assignment. The full and clean-distractor views retain their recorded query and candidate order. The frozen results use 10,000 SDBS and 5,000 VB-Mols paired formula-cluster bootstrap draws with seed 624.

- `data/operating_point_grids.json.gz` gives the full operating-point results and fold-level fit records for the representation crossing, online replay and earlier rejection controls.
- `data/protected_sha256.csv` gives the original freeze's before and after hashes. It is a provenance record for the upstream workspace. `data/bundle_sha256.json` gives the hashes of the data files shipped here.
- `data/upstream_sources.json` gives exact archive revisions, filenames, checkpoint URLs, and SHA-256 digests for re-scoring.

## Track 2 · Re-score the frozen candidate pairs

Use a separate environment with the Vib2Mol checkout's requirements and CUDA-compatible PyTorch. Original inference used PyTorch 2.11.0+cu128, CUDA 12.8, transformers 4.44.2, fp32 with TF32 disabled, and seed 624. Install this bundle's NumPy and LMDB pins as well. Match the checkpoint and dataset hashes before using an alternative mirror. The CPU track gives the fixed reference for downstream comparisons across hardware.

```sh
git clone https://github.com/X1nyuLu/vib2mol.git upstream/vib2mol
git -C upstream/vib2mol checkout 732806b99abf4aedac07cf56ac34fd670948e338
hf download xinyulu/vib2mol --revision 5c0a1aa60009ac9921e80da3e0019c8ec64abd58 --include 'sdbs/*/vib2mol*/*/epoch999.pth' 'mols/*/vib2mol*/*/epoch999.pth' --local-dir upstream/weights
hf download xinyulu/vibench --repo-type dataset --revision c916bf1d184c1642b33c07cc4281f57afcabb4fa sdbs/sdbs_test.lmdb mols/mols_test.lmdb nist/nist_train.lmdb nist/nist_eval.lmdb nist/nist_test.lmdb --local-dir upstream/vibench
```

The checkpoint globs can be replaced with the six exact `file` values in the manifest. The dataset manifest also records the train and validation files used to establish exposure and build candidate pools. Track 2 reuses the included frozen candidates and stereoless Kekulé SMILES. PubChem PUG REST responses for the main experimental panel are preserved in `data/b1_step1/pubchem_cache_full.json.gz` and the frozen panel records the resulting selections and cap of 50. A fresh PubChem query can return a different pool. [PubChem PUG REST](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest)

Download `raman_spectra_api_compounds.csv` from API Raman Figshare v1 and `pub_data.tgz` from the ETH record using the exact file URLs in `data/upstream_sources.json`. Place them directly under `upstream/`. The external scorer reads the named ETH archive members and uses the frozen ViBench NIST split/key links for the archived IR arrays. Raman median and mean are taken on the native grid before interpolation. Each measured trace is linearly interpolated on the covered portion of the inclusive 400–4000 cm⁻¹, 1,024-point grid, min–max scaled within coverage, and zero-filled outside that range. [API Raman v1](https://doi.org/10.6084/m9.figshare.27931131.v1) · [ETH archive](https://doi.org/10.3929/ethz-b-000586421)

```sh
python -B scripts/rescore_upstream.py --panel sdbs --repo upstream/vib2mol --vibench upstream/vibench --weights upstream/weights --output rescored
python -B scripts/rescore_upstream.py --panel mols --repo upstream/vib2mol --vibench upstream/vibench --weights upstream/weights --output rescored
python -B scripts/rescore_upstream.py --panel external --repo upstream/vib2mol --vibench upstream/vibench --weights upstream/weights --api upstream/raman_spectra_api_compounds.csv --eth upstream/pub_data.tgz --output rescored
```

Main-panel CSVs are keyed by query and candidate IDs. Each score records class 0, class 1, their logit difference and the class-1 probability. The shared checkpoint emits the Raman-only, IR-only, and joint passes with official modality masking. The two unimodal checkpoints emit the independent passes. External NPZ arrays follow the query and candidate order in the frozen external manifest. Track 2 writes separately so the reference scores for Track 1 remain available.

## Licenses and trace provenance

Original analysis code is MIT-licensed. Upstream Vib2Mol code, checkpoint weights, and ViBench assets retain their upstream terms. The Vib2Mol and ViBench Hugging Face releases declare Apache 2.0. API Raman v1 is CC BY 4.0. The ETH Research Collection record specifies CC BY-NC-SA 4.0. The package contains derived outputs and source identifiers. The publisher archives, checkpoints, LMDBs and measured spectral arrays are obtained separately under their own terms.

Figure 1a uses the measured SDBS045 Raman and IR example from the pinned ViBench SDBS test LMDB. The query LMDB key is recorded by the figure data audit. The file hash is checked before reading. The wavenumber axis uses the published 1,024-point range and the traces use the publisher-preprocessed intensities. Redistribute neither raw SDBS spectra nor the SDBS LMDB as part of this code release. Cite SDBSWeb, National Institute of Advanced Industrial Science and Technology, with access date, and follow AIST's conditions for spectrum reuse. [AIST SDBS FAQ](https://sdbs.db.aist.go.jp/Htmls/faq_eng.html) · [ViBench](https://doi.org/10.6084/m9.figshare.28579832)
