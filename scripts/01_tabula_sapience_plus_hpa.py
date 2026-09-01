"""
Step 1: Harmonising Tabula Sapiens pseudobulk RNA expression + HPA IHC inventory.

Reads Tabula Sapiens .h5ad files (manually downloaded from https://figshare.com/articles/dataset/Tabula_Sapiens_v2/27921984) and
HPA file (manually downloaded from https://www.proteinatlas.org/download/tsv/normal_ihc_data.tsv.zip),
computes per-cell-type mean expression
(pseudobulk) for cell types listed in the consensus bridge map, and
saves the result.
"""

import sys
import scanpy as sc
import pandas as pd
import scipy.sparse as sp
import numpy as np
from src.config import PROJECT_ROOT, DATA_DIR, EXT_DIR
from src.pseudobulk import get_ensg_ids, TS_TISSUE_TO_FILE


def section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")

H5AD_FOLDER = PROJECT_ROOT.parent.parent / "tabula" / "raw"
HPA_IHC_RAW = EXT_DIR / "normal_ihc_data.tsv"
BRIDGE_MAP = DATA_DIR / "consensus_bridge_map.csv"

OUT_PSEUDOBULK = DATA_DIR / "ts_rna_pseudobulk.csv"
OUT_INVENTORY = DATA_DIR / "hpa_inventory.csv"

# ===================================================================
# 1. HPA IHC inventory (side output)
# ===================================================================
section("HPA IHC inventory")

if HPA_IHC_RAW.exists():
    hpa_ihc = pd.read_csv(HPA_IHC_RAW, delimiter="\t")
    print(f"HPA IHC raw: {len(hpa_ihc):,} rows")
    print(f"Reliability distribution:\n{hpa_ihc['Reliability'].value_counts()}\n")

    df = hpa_ihc[hpa_ihc["Reliability"] != "Uncertain"]
    hpa_counts = (
        df.groupby(["Tissue", "Cell type"])
        .size()
        .reset_index(name="gene_count")
    )
    hpa_counts.to_csv(OUT_INVENTORY, index=False)
    print(f"Saved: {OUT_INVENTORY} ({len(hpa_counts)} tissue x cell type combos)")
else:
    print(f" HPA IHC file not found in: {HPA_IHC_RAW}")
    sys.exit(1)

# ===================================================================
# 2. Tabula Sapiens pseudobulk
# ===================================================================
section("Tabula Sapiens pseudobulk")

if not H5AD_FOLDER.exists():
    print(f"ERROR: h5ad folder not found: {H5AD_FOLDER}")
    sys.exit(1)

bridge = pd.read_csv(BRIDGE_MAP)
print(f"Bridge map: {len(bridge)} entries")
print(f"Tissues: {bridge['TS_Tissue'].nunique()}")
print(f"Cell types: {bridge['TS_Cell_Type'].nunique()}")
print()


results = []
tissues_processed = []

for ts_tissue in bridge["TS_Tissue"].unique():
    fname = TS_TISSUE_TO_FILE.get(ts_tissue, ts_tissue.lower())
    file_path = H5AD_FOLDER / f"{fname}.h5ad"
    if not file_path.exists():
        print(f"[skip] {ts_tissue}.h5ad not found")
        continue

    print(f"Loading {ts_tissue}...", end="", flush=True)
    adata = sc.read_h5ad(str(file_path))
    gene_ids = get_ensg_ids(adata)

    if "log_normalized" in getattr(adata, "layers", {}):
        X_full = adata.layers["log_normalized"]
        rna_scale = "tabula:layers/log_normalized"
    else:
        X_full = adata.X
        rna_scale = "tabula:X"

    relevant_cells = (
        bridge.loc[bridge["TS_Tissue"] == ts_tissue, "TS_Cell_Type"]
        .dropna()
        .unique()
    )

    n_matched = 0
    for cell in relevant_cells:
        mask = (adata.obs["cell_ontology_class"] == cell).to_numpy()
        n = int(mask.sum())
        if n == 0:
            continue

        X = X_full[mask, :]
        means = (
            np.asarray(X.mean(axis=0)).ravel()
            if sp.issparse(X)
            else np.asarray(X).mean(axis=0)
        )

        results.append(pd.DataFrame({
            "ensembl_id": gene_ids,
            "rna_mean": means,
            "ts_cell_type": cell,
            "ts_tissue": ts_tissue,
            "rna_scale": rna_scale,
            "n_cells": n,
        }))
        n_matched += 1

    tissues_processed.append(ts_tissue)
    print(f"{n_matched} cell types, {adata.n_obs:,} cells")


# ===================================================================
# 3. Save
# ===================================================================
section("Save")

pseudobulk = pd.concat(results, ignore_index=True)
pseudobulk.to_csv(OUT_PSEUDOBULK, index=False)

print(f"Output: {OUT_PSEUDOBULK}")
print(f"Rows: {len(pseudobulk):,}")
print(f"Genes: {pseudobulk['ensembl_id'].nunique():,}")
print(f"Tissues: {pseudobulk['ts_tissue'].nunique()}")
print(f"Cell types: {pseudobulk['ts_cell_type'].nunique()}")
print(f"Tissue x cell combos: {pseudobulk.groupby(['ts_tissue', 'ts_cell_type']).ngroups}")
