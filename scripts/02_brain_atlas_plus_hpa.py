"""
Step 2: Build Brain Cell Atlas pseudobulk + annotate HPA IHC + combine.

Building the matrix combining scRNA with proteomics
Three things happen here:
    1. Reads Brain Cell Atlas h5ad files (downloaded manually from https://data.humancellatlas.org/hca-bio-networks/nervous-system/atlases/brain-v1-0),
     maps dissections to broad HPA
     brain regions and cell types to neuronal/non_neuronal bins, computes
     pseudobulk RNA per (region x bin), weighted-averages across sub-regions.

    2. Annotates the full HPA IHC file with hpa_cell_bin for brain tissues
    (needed by the master matrix builder to match brain RNA with IHC).

    3. Concatenates Tabula pseudobulk + brain pseudobulk,
     computes rna_rank over the full transcriptome, saves combined file.
"""

import sys
import os
import glob

import pandas as pd
import scanpy as sc
import numpy as np
import scipy.sparse as sp



from src.config import PROJECT_ROOT, DATA_DIR, EXT_DIR


from src.cell_types import (
    hpa_brain_celltype_to_bin,
    hpa_is_process_like,
    dissection_to_broad,
    cellbin_from_row,
)

from src.pseudobulk import get_ensg_ids
from src.config import BRAIN_TISSUES


def section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BRAIN_H5AD_DIR = PROJECT_ROOT.parent.parent / "tabula" / "raw" / "brain"
HPA_IHC_RAW = EXT_DIR / "normal_ihc_data.tsv"
TABULA_PSEUDO = DATA_DIR / "ts_rna_pseudobulk.csv"

OUT_BRAIN_PSEUDO = DATA_DIR / "brain_rna_pseudobulk.csv"
OUT_HPA_PROC = DATA_DIR / "normal_ihc_data_proc.csv"
OUT_BRAIN_BRIDGE = DATA_DIR / "brain_bridge_map.csv"
OUT_COMBINED = DATA_DIR / "ts_rna_pseudobulk_plus_brain.csv"

# ===================================================================
# 1. HPA IHC annotation (add hpa_cell_bin for brain tissues)
# ===================================================================
section("Annotate HPA IHC with brain cell bins")

if not HPA_IHC_RAW.exists():
    FileNotFoundError(f"ERROR: HPA IHC file not found: {HPA_IHC_RAW}")

hpa_df = pd.read_csv(HPA_IHC_RAW, delimiter="\t")
print(f"HPA IHC raw: {len(hpa_df):,} rows")

# Add hpa_cell_bin for brain tissues
hpa_df["hpa_cell_bin"] = np.where(
    hpa_df["Tissue"].isin(BRAIN_TISSUES),
    hpa_df["Cell type"].map(hpa_brain_celltype_to_bin),
    np.nan,
)

# Report brain cell type mapping
brain_rows = hpa_df[hpa_df["Tissue"].isin(BRAIN_TISSUES)]
print(f"Brain IHC rows: {len(brain_rows):,}")
print(f"Cell bin distribution:")
for bin_name, count in brain_rows["hpa_cell_bin"].value_counts().items():
    print(f"{bin_name:15s}  {count:6,d}")

# Flag process-like annotations
n_process = brain_rows["Cell type"].map(hpa_is_process_like).sum()
print(f"Process-like annotations: {n_process:,} "
      f"({n_process / len(brain_rows) * 100:.1f}%)")

hpa_df.to_csv(OUT_HPA_PROC, index=False)
print(f"Saved: {OUT_HPA_PROC}")

# ===================================================================
# 2. Brain bridge map
# ===================================================================
section("Brain bridge map")

tissues = sorted(BRAIN_TISSUES)
bins = ["neuronal", "non_neuronal"]

brain_bridge = pd.DataFrame(
    [(t, b, t, b) for t in tissues for b in bins],
    columns=["HPA_Tissue", "HPA_Cell_Bin", "Atlas_Tissue", "Atlas_Cell_Bin"],
)
brain_bridge.to_csv(OUT_BRAIN_BRIDGE, index=False)
print(f"Saved: {OUT_BRAIN_BRIDGE} ({len(brain_bridge)} entries)")

# ===================================================================
# 3. Brain Cell Atlas pseudobulk
# ===================================================================
section("Brain Cell Atlas pseudobulk")

if not BRAIN_H5AD_DIR.exists():
    print(f"ERROR: Brain h5ad folder not found: {BRAIN_H5AD_DIR}")
    sys.exit(1)

brain_paths = sorted(glob.glob(str(BRAIN_H5AD_DIR / "*.h5ad")))
print(f"Found {len(brain_paths)} brain h5ad files")

brain_rows = []

for p in brain_paths:
    fname = os.path.basename(p)
    print(f"Loading {fname}..", end="", flush=True)

    adata = sc.read_h5ad(p)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    gene_ids = get_ensg_ids(adata)

    X_full = adata.X
    rna_scale = "brain_atlas:X"

    obs = adata.obs.copy()
    obs["ts_tissue"] = obs["dissection"].map(dissection_to_broad)
    obs["ts_cell_type"] = [
        cellbin_from_row(ct, sc_term)
        for ct, sc_term in zip(obs["cell_type"], obs["supercluster_term"])
    ]

    # Exclude unmapped regions and unknown cell types
    obs = obs[(obs["ts_tissue"] != "OTHER") & (obs["ts_cell_type"] != "unknown")]

    n_groups = 0
    for (tiss, ct), sub in obs.groupby(["ts_tissue", "ts_cell_type"], observed=True):
        mask = adata.obs_names.isin(sub.index)
        n = int(mask.sum())
        if n == 0:
            continue

        X = X_full[mask, :]
        means = (
            np.asarray(X.mean(axis=0)).ravel()
            if sp.issparse(X)
            else np.asarray(X).mean(axis=0)
        )

        brain_rows.append(pd.DataFrame({
            "ensembl_id": gene_ids,
            "rna_mean": means,
            "ts_cell_type": ct,
            "ts_tissue": tiss,
            "rna_scale": rna_scale,
            "n_cells": n,
        }))
        n_groups += 1

    print(f"{n_groups} region x bin groups, {adata.n_obs:,} cells")

# ===================================================================
# Aggregate across sub-regions (weighted by cell count)
# ===================================================================
section("Aggregate brain pseudobulk")

brain_df = pd.concat(brain_rows, ignore_index=True)
print(f"Pre-aggregation: {len(brain_df):,} rows")

brain_df = (
    brain_df.groupby(
        ["ensembl_id", "ts_tissue", "ts_cell_type", "rna_scale"],
        as_index=False,
    )
    .apply(
        lambda g: pd.Series({
            "rna_mean": np.average(g["rna_mean"], weights=g["n_cells"]),
            "n_cells": g["n_cells"].sum(),
        })
    )
    .reset_index(drop=True)
)

print(f"Post-aggregation: {len(brain_df):,} rows")
print(f"Regions: {brain_df['ts_tissue'].nunique()}")
print(f"Bins: {brain_df['ts_cell_type'].value_counts().to_dict()}")
print(f"Genes: {brain_df['ensembl_id'].nunique():,}")

# Sanity
print("\nSanity checks:")
print(f"Unknown cell types present: {(brain_df['ts_cell_type'] == 'unknown').any()}")
print(f"Region x bin breakdown:")
for (tiss, ct), grp in brain_df.groupby(["ts_tissue", "ts_cell_type"]):
    max_cells = grp["n_cells"].max()
    n_genes = grp["ensembl_id"].nunique()
    print(f"{tiss:20s} x {ct:15s}  {n_genes:6,d} genes  max_cells={max_cells:,}")

brain_df.to_csv(OUT_BRAIN_PSEUDO, index=False)
print(f"\nSaved: {OUT_BRAIN_PSEUDO}")

# ===================================================================
# Combine Tabula + Brain + compute rna_rank
# ===================================================================
section("Combine Tabula + Brain pseudobulk")

if not TABULA_PSEUDO.exists():
    print(f"ERROR: Tabula pseudobulk not found: {TABULA_PSEUDO}")
    sys.exit(1)

tabula_df = pd.read_csv(TABULA_PSEUDO)
brain_df = pd.read_csv(OUT_BRAIN_PSEUDO)

print(f"Tabula: {len(tabula_df):,} rows")
print(f"Brain: {len(brain_df):,} rows")

# Align columns and concatenate
common_cols = [c for c in tabula_df.columns if c in brain_df.columns]
combined = pd.concat([tabula_df[common_cols], brain_df[common_cols]], ignore_index=True)

# Compute rna_rank over the full transcriptome (before any IHC filtering)
combined["rna_rank"] = (
    combined.groupby(["ts_tissue", "ts_cell_type", "rna_scale"])["rna_mean"]
    .rank(pct=True)
)

combined.to_csv(OUT_COMBINED, index=False)

print(f"\nCombined output: {OUT_COMBINED}")
print(f"Rows: {len(combined):,}")
print(f"Genes: {combined['ensembl_id'].nunique():,}")
print(f"Tissues: {combined['ts_tissue'].nunique()}")
print(f"Sources:")
for src, n in combined["rna_scale"].value_counts().items():
    print(f"{src:35s}  {n:,}")
print(f"rna_rank range: [{combined['rna_rank'].min():.4f}, {combined['rna_rank'].max():.4f}]")