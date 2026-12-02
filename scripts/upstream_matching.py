"""Official matching wrapper used for the frozen forward passes."""
from collections import Counter
from contextlib import ExitStack

import numpy as np
import torch

MODES = ("raman", "ir")
MMM = ("raman", "ir", "joint")
SEED = 624
SMILES = "candidate_kekule_smiles"


class Scorer:
    def __init__(self, key, weight, device, repo):
        import torch
        from scripts.infer_retrieval import BaseCollator, build_model, put_on_device, seed_everything

        self.torch, self.device, self.put_on_device = torch, device, put_on_device
        self.modes = list(MODES) if key == "mmm" else [key.removeprefix("indep_")]
        self.outputs = MMM if key == "mmm" else (key,)
        seed_everything(SEED)
        model = build_model(weight["official_flags"]["--model"], spectral_channel=len(self.modes))
        state = torch.load(weight["path"], map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
        del state
        self.model = model.to(device).eval()
        self.collator = BaseCollator(tokenizer_path=str(repo / "models/MolTokenizer"), spectral_types=self.modes)

    def score(self, rows, queries, size, audit=False, progress=False):
        torch, model, collator = self.torch, self.model, self.collator
        results = {m: np.empty((len(rows), 4), dtype=np.float32) for m in self.outputs}
        verified = Counter()
        with torch.inference_mode():
            for start in range(0, len(rows), size):
                batch = rows[start:start + size]
                query_rows = [queries[r["query_id"]] for r in batch]
                smiles = [r["candidate_kekule_smiles"] for r in batch]
                spectra = collator.process_spectra(query_rows, self.modes)
                tokens = collator.process_smiles([{"smiles": s} for s in smiles])
                if set(spectra) != set(self.modes) or (tokens["input_ids"] == collator.tokenizer.unk_token_id).any():
                    raise ValueError("Unexpected model input")
                data = self.put_on_device({**spectra, "smiles": tokens}, self.device)
                if audit:
                    for m in self.modes:
                        expected_query = torch.from_numpy(np.stack([q[m] for q in query_rows])).float().unsqueeze(1)
                        assert torch.equal(data[m].cpu(), expected_query)
                    unpadded = collator.tokenizer(smiles, truncation=False)["input_ids"]
                    for t, mask, reference in zip(tokens["input_ids"], tokens["attention_mask"], unpadded, strict=True):
                        assert t[mask.bool()].tolist() == reference
                for mode in self.outputs:
                    raman_only, ir_only = mode == "raman", mode == "ir"
                    with ExitStack() as hooks:
                        if audit:
                            expected = torch.cat([data[m] for m in self.modes], dim=1)
                            if raman_only or ir_only:
                                expected[:, 1 if raman_only else 0, :] = model.spectral_mask_token

                            def spectral_hook(_module, args):
                                assert torch.equal(args[0], expected)
                                verified[f"{mode}_spectral_pairs"] += len(batch)

                            def token_hook(_module, args):
                                assert torch.equal(args[0], data["smiles"]["input_ids"])
                                verified[f"{mode}_token_pairs"] += len(batch)

                            hooks.enter_context(model.spectral_encoding.register_forward_pre_hook(spectral_hook))
                            hooks.enter_context(model.molecular_encoding.register_forward_pre_hook(token_hook))
                        logits = model.matching(data, raman_only=raman_only, ir_only=ir_only)
                    if logits.shape != (len(batch), 2) or logits.dtype != torch.float32:
                        raise ValueError("Unexpected matching scores")
                    values = torch.column_stack((logits[:, 1] - logits[:, 0], logits.softmax(1)[:, 1], logits))
                    results[mode][start:start + len(batch)] = values.cpu().numpy()
                if progress and (start // size % 64 == 0 or start + size >= len(rows)):
                    print(f"{'/'.join(self.outputs)}: {start + len(batch):,}/{len(rows):,}", flush=True)
        if audit:
            assert all(verified[f"{mode}_{kind}_pairs"] == len(rows)
                       for mode in self.outputs for kind in ("spectral", "token"))
        if not all(np.isfinite(values).all() for values in results.values()):
            raise ValueError("Nonfinite matching scores")
        return results, dict(verified)


def cached_group(scorer, mode, query_rows, candidates, batch):
    """Reuse the official spectral encoder output across matching pairs."""
    model, collator = scorer.model, scorer.collator
    modes = scorer.modes
    chosen = [mode.removeprefix("indep_")] if mode != "joint" else modes
    flattened = [np.concatenate([r[m] for m in chosen]) for r in query_rows]
    _, index, inverse = np.unique(np.stack(flattened), axis=0, return_index=True, return_inverse=True)
    token_input = [{ "smiles": c[SMILES]} for c in candidates]
    tokens = scorer.put_on_device(collator.process_smiles(token_input), scorer.device)
    assert not (tokens["input_ids"] == collator.tokenizer.unk_token_id).any()
    with torch.inference_mode():
        token_embeds = model.molecular_encoding(tokens["input_ids"], use_cls_token=True)
        mask = tokens["attention_mask"]
        mask = torch.cat((torch.ones_like(mask[:, :1]), mask), dim=1)
        memory = []
        for start in range(0, len(index), batch):
            unique = [query_rows[i] for i in index[start:start+batch]]
            inputs = scorer.put_on_device(collator.process_spectra(unique, modes), scorer.device)
            raw = model.load_spectra(inputs)
            if len(modes) == 2 and mode in ("raman", "ir"):
                raw[:, 1 if mode == "raman" else 0, :] = model.spectral_mask_token
            memory.append(model.spectral_encoder(model.spectral_encoding(raw))["hidden_states"])
        memory = torch.cat(memory)
        output = np.empty((len(query_rows) * len(candidates), 4), dtype=np.float32)
        for start in range(0, len(output), batch):
            rows = np.arange(start, min(start + batch, len(output)))
            q, c = np.divmod(rows, len(candidates))
            c = torch.as_tensor(c, device=scorer.device)
            q = torch.as_tensor(inverse[q], device=scorer.device)
            logits = model.molecular_encoder(token_embeds[c], memory=memory[q], src_mask=None,
                                             tgt_mask=mask[c], multimodal=True)["proj_output"]
            values = torch.column_stack((logits[:, 1] - logits[:, 0], logits.softmax(1)[:, 1], logits))
            output[rows] = values.cpu().numpy()
    assert np.isfinite(output).all()
    return output.reshape(len(query_rows), len(candidates), 4)


