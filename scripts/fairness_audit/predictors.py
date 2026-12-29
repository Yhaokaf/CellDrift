"""Identical forward calls for the main benchmark and secondary analyses."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from native import resolve_repo_dir
from protocol import RESULTS, verify, doser_type


def crisp_predictor(ae, d2i, device, batch_size=512):
    ae.eval()

    @torch.no_grad()
    def predict(X, FM, drug, dose, ct):
        outs = []
        d_id = d2i[drug]
        for st in range(0, len(X), batch_size):
            ed = min(st + batch_size, len(X))
            n = ed - st
            y, *_ = ae.predict(
                genes=torch.as_tensor(X[st:ed], device=device),
                cell_embeddings=torch.as_tensor(FM[st:ed], device=device),
                drugs_idx=torch.full((n,), d_id, device=device, dtype=torch.long),
                dosages=torch.full((n,), float(dose), device=device),
            )
            outs.append(y.cpu().numpy())
        return np.concatenate(outs)

    return predict


def chem_predictor(model, d2i, device, batch_size=512):
    model.eval()

    @torch.no_grad()
    def predict(X, FM, drug, dose, ct):
        means = []
        for chunk in torch.from_numpy(X).split(batch_size):
            rec, _ = model.predict(
                genes=chunk.to(device),
                drugs_idx=torch.full((len(chunk),), d2i[drug], dtype=torch.long, device=device),
                dosages=torch.full((len(chunk),), float(dose), device=device),
                covariates=None,
            )
            means.append(rec[:, : X.shape[1]].cpu().numpy())
        return np.concatenate(means)

    return predict


def cellflow_predictor(cache, info):
    meta = json.loads(cache["metadata"].item())
    verify(info, meta.pop("split_info"))
    verify(info, json.loads(cache["split_info"].item()))
    meta["training_repo"] = meta.pop("upstream")
    mu, L = cache["pca_mean"], cache["pca_loadings"]
    records = json.loads(cache["index_json"].item())
    keys = {(r["split"], r["cell_type"], r["drug"], r["dose"]): r["array_key"] for r in records}
    if len(keys) != len(records) or any(k[0] != "ood" for k in keys):
        raise ValueError("Duplicate or non-OOD predictions")

    def predict(X, FM, drug, dose, ct, *, positions=None):
        z = cache[keys["ood", str(ct), str(drug), float(dose)]]
        if positions is not None:
            z = z[positions]
        if z.shape != (len(X), len(L)):
            raise ValueError("Mismatched control or PC count")
        return z @ L + mu

    return predict, meta


def load_crisp(path, info, device, settings=None):
    sys.path.insert(0, str(resolve_repo_dir("crisp")))
    from CRISP.model import PertAE

    record = json.loads(path.with_suffix(".split.json").read_text())
    verify(info, record["split_info"])
    if settings is not None and record["settings"] != settings:
        raise ValueError("Checkpoint training configuration mismatch")
    sd, init_args, _ = torch.load(path, map_location="cpu", weights_only=False)
    ae = PertAE(
        **init_args,
        drug_embeddings=torch.nn.Embedding.from_pretrained(sd["drug_embeddings.weight"]),
        device=str(device),
    )
    ae.load_state_dict(sd)
    return ae.to(device).eval()


def load_predictor(name, adata, cfg, info, device, checkpoint=None):
    from celldrift import CellDriftModel
    from celldrift.utils import set_seed

    suffix = f"{info['dataset']}_{info['split']}_s{info['data_seed']}"
    stems = {
        "celldrift": "celldrift",
        "crisp": "crisp_strict_percell",
        "chemcpa": "chemcpa_v2_mean",
        "cellflow": "cellflow",
    }
    ext = ".npz" if name == "cellflow" else ".pt"
    path = Path(checkpoint) if checkpoint else RESULTS / name / f"{stems[name]}_{suffix}{ext}"
    if name == "cellflow":
        return cellflow_predictor(np.load(path, allow_pickle=False), info)[0]
    if name == "crisp":
        ae = load_crisp(path, info, device)
        from CRISP.data import drug_to_idx

        d2i = drug_to_idx(adata.obs[cfg.perturbation_key].astype(str).to_numpy())[2]
        fun = crisp_predictor(ae, d2i, device)
    elif name == "chemcpa":
        sys.path.insert(0, str(resolve_repo_dir("chemcpa")))
        from chemCPA.model import ComPert

        ck = torch.load(path, map_location="cpu", weights_only=False)
        verify(info, ck["split_info"])
        d2i = ck["drug_to_idx"]
        emb = torch.nn.Embedding.from_pretrained(ck["state_dict"]["drug_embeddings.weight"], freeze=True)
        model = ComPert(
            num_genes=adata.n_vars,
            num_drugs=len(d2i),
            num_covariates=[0],
            device=device,
            seed=info["data_seed"],
            doser_type=doser_type(ck),
            decoder_activation=ck["decoder_activation"],
            hparams=ck["hparams"],
            drug_embeddings=emb,
            use_drugs_idx=True,
        )
        model.load_state_dict(ck["state_dict"])
        fun = chem_predictor(model.to(device), d2i, device)
    elif name == "celldrift":
        model, extra = CellDriftModel.from_checkpoint(str(path), map_location=str(device))
        verify(info, extra["split_info"])
        model = model.to(device).eval()

        def fun(X, FM, drug, dose, ct):
            return model.predict_pool(
                X, FM, extra["drug_to_idx"][drug], dose, device=device, use_flow=True, steps=4
            )

    else:
        raise ValueError(name)
    set_seed(info["data_seed"])
    return fun
