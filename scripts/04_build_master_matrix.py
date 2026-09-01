"""
Step 4. Building the master feature matrix using all files generated in steps 1-3 + generating new features.
Steps 5 onwards are analysis.

  1. Extracting gene features from FASTA + BioMart (including PEST, CAI,
     Kozak, UTR features)
  2. Merges external database features (Uniprot, CORUM, TargetScan)
  3. Builds uORF features (sORFs.org)
  4. Builds RBP binding features (ENCODE eCLIP)
  5. Joins RNA pseudobulk (Tabula + Brain Atlas) with HPA IHC via bridge maps
  6. Multiple fine-grained HPA cell types that
    map to the same RNA cell bin are aggregated (max protein_score, exclude
     process-like brain annotations)
  7. Applies quality filters (Reliability, min cells)
  8. Saves the ML-ready parquet + data dictionary
"""


import gzip
import sys
import warnings
from datetime import date
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Project setup
# ---------------------------------------------------------------------------
from src.config import (
    DATA_DIR, EXT_DIR, ML_DIR, MIN_CELLS,
    BRAIN_TISSUES, SCORE_MAP, EXCLUDED_RELIABILITY, MIN_GENES_PER_TISSUE
)
from src.fasta import (
    parse_cdna_fasta, parse_protein_fasta_with_features,
)
from src.cell_types import hpa_is_process_like
from src.features import ALL_FEATURES_V4, ALL_FEATURES_V3, ALL_GENE_FEATURES
from src.pseudobulk import aggregate_group

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RNA_COMBINED = DATA_DIR / "ts_rna_pseudobulk_plus_brain.csv"
HPA_IHC = DATA_DIR / "normal_ihc_data_proc.csv"
BRIDGE_TABULA = DATA_DIR / "consensus_bridge_map.csv"
BIOMART_FEATURES = EXT_DIR / "mart_export_features.txt"
CDNA_FASTA = EXT_DIR / "mart_export_fasta.txt"
PROTEIN_FASTA = EXT_DIR / "mart_export_proteins.txt"
EXTERNAL_FEAT = EXT_DIR / "external_features.csv"
SORFS_CSV = EXT_DIR / "sorfs_human_5utr.csv"
ECLIP_BED_DIR = EXT_DIR / "eclip_beds"

gene_feat_path = DATA_DIR / "gene_features.csv"
out_csv = DATA_DIR / "master_feature_matrix.csv"


def section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


# ===================================================================
# STEP 1: Gene-level features
# ===================================================================
section("STEP 1: Gene-level features from sequence + BioMart")

# 1a. BioMart structural features
print("Loading BioMart features...")
bm = pd.read_csv(BIOMART_FEATURES, sep="\t")
bm_features = bm.groupby("Gene stable ID").agg({
    "Transcript count": "first",
    "Transcript length (including UTRs and CDS)": "first",
    "Exon stable ID": "nunique",
}).rename(columns={"Exon stable ID": "exon_count"}).reset_index()
print(f"  {len(bm_features)} genes from BioMart")

print("Parsing cDNA FASTA (CAI, Kozak, UTR features)...")
cdna_df = parse_cdna_fasta(str(CDNA_FASTA))
print(f"  {len(cdna_df)} transcripts parsed")

cdna_keep = [
    "Gene stable ID", "manual_gc_content",
    "cai", "kozak_score", "kozak_category",
    "utr5_length", "utr3_length", "cds_length",
    "utr5_gc", "utr3_gc", "utr3_to_cds_ratio",
]
cdna_df = cdna_df[[c for c in cdna_keep if c in cdna_df.columns]]

# Protein biophysics + PEST (extended features)
print("Parsing protein FASTA (biophysics + PEST features)...")
prot_df = parse_protein_fasta_with_features(str(PROTEIN_FASTA))
print(f"{len(prot_df)} proteins parsed")

# Merge all sequence/BioMart gene features
print("Merging gene features")
gene_features = bm_features.merge(cdna_df, on="Gene stable ID", how="inner")
gene_features = gene_features.merge(
    prot_df, left_on="Gene stable ID", right_on="ensembl_id", how="inner"
)

gene_features.drop(columns=["ensembl_id"], inplace=True)
gene_features = gene_features.drop_duplicates(subset=["Gene stable ID"])
print(f"{len(gene_features)} genes with complete sequence features")

# External database features (subcellular, CORUM, TargetScan)
if EXTERNAL_FEAT.exists():
    print("Loading external features (subcellular, CORUM, TargetScan)...")
    ext_df = pd.read_csv(EXTERNAL_FEAT)
    gene_features = gene_features.merge(
        ext_df, left_on="Gene stable ID", right_on="ensembl_id", how="left"
    )
    gene_features.drop(columns=["ensembl_id"], inplace=True, errors="ignore")
    print(f"External features merged: {len(ext_df)} genes available")
    if {"n_conserved_mirna_sites", "utr3_length"}.issubset(gene_features.columns):
        denom_kb = gene_features["utr3_length"] / 1000.0
        gene_features["mirna_site_density"] = np.where(
            denom_kb > 0,
            gene_features["n_conserved_mirna_sites"] / denom_kb,
            np.nan,
        )
else:
    print(f"[skip]External features file not found: {EXTERNAL_FEAT}") # should not fire.

# ===================================================================
# STEP 1: uORF features
# ===================================================================
section("STEP 1: uORF features (sORFs.org)")

gene_ids = gene_features[["Gene stable ID"]].rename(columns={"Gene stable ID": "ensembl_id"})
uorf_features = None

if SORFS_CSV.exists():
    print(f"Loading {SORFS_CSV.name}")
    sorfs = pd.read_csv(SORFS_CSV, low_memory=False)
    sorfs.columns = [c.lower().strip() for c in sorfs.columns]
    print(f"Rows: {len(sorfs):,}  cols: {list(sorfs.columns[:8])}")

    ensg_col = "gene_id"

    if ensg_col in sorfs.columns:
        sorfs["ensembl_id"] = sorfs[ensg_col].astype(str).str.split(".").str[0] # they look fine but just in case

        len_col = "sorf_length"
        phast_col = "phastcon"

        grp = sorfs.groupby("ensembl_id")
        uorf_agg = pd.DataFrame({
            "uorf_count": grp.size(),
            "uorf_max_length_aa": grp[len_col].max(),
            "uorf_mean_length_aa": grp[len_col].mean(),
        }).reset_index()
        uorf_agg["has_uorf"] = 1

        uorf_agg = uorf_agg.merge(
            grp[phast_col].mean().rename("uorf_mean_phastcon").reset_index(),
            on="ensembl_id", how="left"
        )

        uorf_features = uorf_agg
        print(f"Genes with uORF annotations: {len(uorf_agg):,}")
    else:
        print("Could not identify ENSG column")
        sys.exit(1)
else:
    FileNotFoundError(f"{SORFS_CSV.name} not found in external_data")

uorf_features = uorf_features.drop_duplicates("ensembl_id")
uorf_features.to_csv(EXT_DIR / "uorf_features.csv", index=False)
print(f"Saved: uorf_features.csv")

gene_features = gene_features.merge(
    uorf_features, left_on="Gene stable ID", right_on="ensembl_id", how="left"
)
gene_features.drop(columns=["ensembl_id"], inplace=True, errors="ignore")
uorf_cols = [c for c in uorf_features.columns if c != "ensembl_id"]
for col in uorf_cols:
    gene_features[col] = gene_features[col].fillna(0)
print(f"uORF features merged ({len(uorf_cols)} cols)")

# ===================================================================
# STEP 1: RBP binding features (POSTAR3 / ENCODE eCLIP)
# ===================================================================
section("STEP 1: RBP binding features")

rbp_features = None

if ECLIP_BED_DIR.exists():
    bed_files = list(ECLIP_BED_DIR.glob("*.bed.gz")) + list(ECLIP_BED_DIR.glob("*.bed"))
    print(f"ENCODE eCLIP fallback: {len(bed_files)} BED files")
    gene_coords_path = EXT_DIR / "gene_coordinates_grch38.tsv"

    if bed_files and gene_coords_path.exists():
        gene_coords = pd.read_csv(gene_coords_path, sep="\t", low_memory=False)
        gene_coords.columns = ["ensembl_id", "chrom", "start", "end"]
        gene_coords["ensembl_id"] = gene_coords["ensembl_id"].str.split(".").str[0]
        gene_coords["chrom"] = gene_coords["chrom"].astype(str)
        gene_coords = gene_coords[gene_coords["chrom"].str.match(r'^(\d+|X|Y|MT)$')]

        rbp_binding = {e: set() for e in gene_coords["ensembl_id"]}
        for bed_path in bed_files:
            rbp = bed_path.stem.split("_")[0].upper()
            opener = gzip.open if str(bed_path).endswith(".gz") else open
            peaks = []
            with opener(str(bed_path), "rt") as fh:
                for line in fh:
                    if line.startswith(("#", "track", "browser")):
                        continue
                    p = line.strip().split("\t")
                    if len(p) >= 3:
                        try:
                            peaks.append((p[0], int(p[1]), int(p[2])))
                        except ValueError:
                            pass
            if not peaks:
                continue
            pdf = pd.DataFrame(peaks, columns=["chrom", "ps", "pe"])
            pdf["chrom"] = pdf["chrom"].str.replace("^chr", "", regex=True)
            for chrom, cpk in pdf.groupby("chrom"):
                cg = gene_coords[gene_coords["chrom"] == chrom][["ensembl_id", "start", "end"]].values
                ps_arr = cpk["ps"].values
                pe_arr = cpk["pe"].values
                for ensg, g_start, g_end in cg:
                    if np.any((ps_arr < g_end) & (pe_arr > g_start)):
                        rbp_binding[ensg].add(rbp)

        rows = [{"ensembl_id": e,
                 "rbp_n_binding_rbps": len(rs),
                 "rbp_hur_binding": int(any(r in {"ELAVL1", "HUR"} for r in rs)),
                 "rbp_hnrnp_binding": int(any(r.startswith("HNRNP") for r in rs)),
                 "rbp_pumilio_binding": int(any(r in {"PUM1", "PUM2"} for r in rs)),
                 "rbp_destab_binding": int(any(r in {"ZC3H12A", "TTP", "ZFP36"} for r in rs))}
                for e, rs in rbp_binding.items() if rs]
        if rows:
            rbp_features = pd.DataFrame(rows)
            print(f"Genes with eCLIP peaks: {len(rbp_features):,}")
    else:
        if not gene_coords_path.exists():
            FileNotFoundError(f"gene_coordinates_grch38.tsv not found")

if rbp_features is None:
    print("No RBP data found, check the folder.")
    rbp_features = gene_ids.copy()
    for c in ["rbp_n_binding_rbps",
              "rbp_hur_binding", "rbp_hnrnp_binding",
              "rbp_pumilio_binding", "rbp_destab_binding"]:
        rbp_features[c] = 0

rbp_features = rbp_features.drop_duplicates("ensembl_id")

if "cds_length" in gene_features.columns:
    cds_lookup = gene_features[["Gene stable ID", "cds_length"]].rename(
        columns={"Gene stable ID": "ensembl_id"}
    )
    rbp_features = rbp_features.merge(cds_lookup, on="ensembl_id", how="left")
    rbp_features["rbp_binding_density"] = (
            rbp_features["rbp_n_binding_rbps"] / rbp_features["cds_length"].clip(lower=1)
    )
    rbp_features.drop(columns=["cds_length"], inplace=True)

rbp_features.to_csv(DATA_DIR / "rbp_features.csv", index=False)
print(f"Saved: rbp_features.csv  ({len(rbp_features):,} genes)")

gene_features = gene_features.merge(
    rbp_features, left_on="Gene stable ID", right_on="ensembl_id", how="left"
)
gene_features.drop(columns=["ensembl_id"], inplace=True, errors="ignore")
rbp_cols = [c for c in rbp_features.columns if c != "ensembl_id"]
for col in rbp_cols:
    gene_features[col] = gene_features[col].fillna(0)
print(f"RBP features merged ({len(rbp_cols)} cols)")

gene_features.to_csv(gene_feat_path, index=False)
print(f"\nSaved: {gene_feat_path}")

# Feature inventory
n_sequence = len([c for c in ALL_GENE_FEATURES if c in gene_features.columns])
n_external = len([c for c in ALL_FEATURES_V3 if c in gene_features.columns]) - n_sequence
n_uorf_rbp = len([c for c in ALL_FEATURES_V4 if c in gene_features.columns]) - n_sequence - n_external
print(f"Sequence-derived features : {n_sequence}")
print(f"External database features: {n_external}")
print(f"uORF + RBP features       : {n_uorf_rbp}")
print(f"Total gene features       : {n_sequence + n_external + n_uorf_rbp}")

# ===================================================================
# STEP 2: Load RNA + IHC + bridge
# ===================================================================
section("STEP 2: Load RNA pseudobulk + HPA IHC")

# Combined RNA pseudobulk (Tabula + Brain)
rna_df = pd.read_csv(RNA_COMBINED)
print(f"RNA pseudobulk: {len(rna_df):,} rows")
print(f"Sources: {rna_df['rna_scale'].value_counts().to_dict()}")

# HPA IHC data
hpa_ihc = pd.read_csv(HPA_IHC)
hpa_ihc["ensembl_id"] = hpa_ihc["Gene"].astype(str).str.split(".").str[0]
print(f"HPA IHC: {len(hpa_ihc):,} rows")


valid_levels = list(SCORE_MAP.keys())
hpa_filtered = hpa_ihc[
    hpa_ihc["Level"].isin(valid_levels)
    & ~hpa_ihc["Reliability"].isin(EXCLUDED_RELIABILITY)
    ].copy()
hpa_filtered["protein_score"] = hpa_filtered["Level"].map(SCORE_MAP)
print(f"After reliability + level filter: {len(hpa_filtered):,} rows")

# Bridge map, this is manually put together file. I need to put it to Sups
bridge = pd.read_csv(BRIDGE_TABULA)
print(f"Bridge map: {len(bridge)} entries across {bridge['TS_Tissue'].nunique()} tissues")

# ===================================================================
# STEP 3: Merge RNA x gene features
# ===================================================================
section("STEP 3: Merge RNA with gene features")

master = rna_df.merge(
    gene_features,
    left_on="ensembl_id", right_on="Gene stable ID",
    how="left"
)
master.drop(columns=["Gene stable ID"], inplace=True, errors="ignore")
coverage = master["protein_length"].notna().mean()
print(f"Gene feature coverage: {coverage:.1%}")
print(f"Shape after merge: {master.shape}")

# ===================================================================
# STEP 4: Merge RNA x HPA IHC
# ===================================================================
section("STEP 4: Join RNA with HPA IHC via bridge maps")

# Split into brain and non-brain
is_brain = master["rna_scale"].eq("brain_atlas:X")
master_tabula = master[~is_brain].copy()
master_brain = master[is_brain].copy()

print(f"Tabula rows: {len(master_tabula):,}")
print(f"Brain rows:  {len(master_brain):,}")

# Tabula to HPA via consensus bridge
rna_with_bridge = master_tabula.merge(
    bridge,
    left_on=["ts_tissue", "ts_cell_type"],
    right_on=["TS_Tissue", "TS_Cell_Type"],
    how="inner",
)

tabula_match = rna_with_bridge.merge(
    hpa_filtered,
    left_on=["ensembl_id", "HPA_Tissue", "HPA_Cell_Type"],
    right_on=["ensembl_id", "Tissue", "Cell type"],
    how="inner",
    suffixes=("", "_hpa"),
)
print(f"Tabula matched: {len(tabula_match):,} rows")

# Brain to HPA via neuronal/non_neuronal bins
hpa_brain = hpa_filtered[hpa_filtered["Tissue"].isin(BRAIN_TISSUES)].copy()

# Excluding process-like annotations (neuropil, synapses, etc.).
process_mask = hpa_brain["Cell type"].map(hpa_is_process_like)
n_process = process_mask.sum()
hpa_brain = hpa_brain[~process_mask].copy()
print(f"Brain IHC: excluded {n_process:,} process-like rows "
      f"({n_process / (len(hpa_brain) + n_process):.1%})")

brain_match = master_brain.merge(
    hpa_brain,
    left_on=["ensembl_id", "ts_tissue", "ts_cell_type"],
    right_on=["ensembl_id", "Tissue", "hpa_cell_bin"],
    how="inner",
    suffixes=("", "_hpa"),
)
print(f"Brain matched: {len(brain_match):,} rows")

# Combine
raw_matrix = pd.concat([tabula_match, brain_match], ignore_index=True)
print(f"Combined (before dedup): {len(raw_matrix):,} rows")

# ===================================================================
# STEP 5: Resolve duplicates
# ===================================================================
section("STEP 5: Resolve duplicate (gene x tissue x cell_type) rows")

key_cols = ["ensembl_id", "ts_tissue", "ts_cell_type"]

n_before = len(raw_matrix)
n_dup_rows = raw_matrix.duplicated(subset=key_cols, keep=False).sum()
n_dup_groups = raw_matrix[raw_matrix.duplicated(subset=key_cols, keep=False)] \
    .groupby(key_cols).ngroups
print(f"Duplicate groups: {n_dup_groups:,}")
print(f"Rows involved: {n_dup_rows:,} ({n_dup_rows / n_before * 100:.1f}%)")

# Count conflicts before resolution
n_conflicts_before = raw_matrix.groupby(key_cols)["protein_score"] \
    .apply(lambda x: x.nunique() > 1).sum()
print(f"Groups with conflicting protein_scores: {n_conflicts_before:,}")

# --- Aggregation strategy ---
# For each (gene, tissue, cell_type):
#   - protein_score: MAX (if detected anywhere in the bin, it's detected)
#   - Level: corresponding to the max score
#   - Reliability: best available (Enhanced > Supported > Approved)
#   - RNA features: identical across duplicates (from pseudobulk), take first
#   - Gene features: identical, take first
#   - IHC metadata (Cell type, IHC tissue name): join unique values

rna_gene_cols = [c for c in raw_matrix.columns if c not in [
    "HPA_Tissue", "HPA_Cell_Type", "TS_Tissue", "TS_Cell_Type",
    "Gene", "Gene name", "Tissue", "IHC tissue name", "Cell type",
    "Level", "Reliability", "protein_score", "hpa_cell_bin",
    "Gene_hpa", "Gene name_hpa", "Reliability_hpa",
]]

print("Aggregating...")
matrix = raw_matrix.groupby(key_cols, group_keys=False).apply(aggregate_group)
matrix = matrix.reset_index(drop=True)

n_after = len(matrix)
print(f"Rows: {n_before:,} -> {n_after:,} (removed {n_before - n_after:,})")

assert matrix.duplicated(subset=key_cols).sum() == 0, "Duplicates still present!"
print("No duplicates remain")

# ===================================================================
# STEP 6: Clean columns
# ===================================================================
section("STEP 6: Clean up columns")

drop_cols = [
    "HPA_Tissue", "HPA_Cell_Type", "TS_Tissue", "TS_Cell_Type",
    "Gene_hpa", "Gene name_hpa", "Reliability_hpa",
    "isoform_rule", "kozak_category",
]
existing_drops = [c for c in drop_cols if c in matrix.columns]
matrix.drop(columns=existing_drops, inplace=True)
print(f"Dropped {len(existing_drops)} columns: {existing_drops}")

rename_map = {
    "Gene": "ensembl_id_hpa",
    "Gene name": "gene_symbol",
    "Tissue": "hpa_tissue",
    "IHC tissue name": "ihc_tissue_name",
    "Cell type": "hpa_cell_type",
}
matrix.rename(columns={k: v for k, v in rename_map.items() if k in matrix.columns}, inplace=True)

if "ensembl_id_hpa" in matrix.columns:
    matrix.drop(columns=["ensembl_id_hpa"], inplace=True)

print(f"Final columns ({len(matrix.columns)}): {list(matrix.columns)}")

# ===================================================================
# STEP 7: Build ML targets + derived features
# ===================================================================
section("STEP 7: ML targets + derived features")

matrix["y_bin"] = (matrix["protein_score"] > 0).astype(int)
matrix["y_ord"] = matrix["protein_score"].astype(int)


if "rna_rank" not in matrix.columns or matrix["rna_rank"].isna().all():
    print("WARNING: rna_rank missing from RNA file, recomputing on filtered data")
    matrix["rna_rank"] = (
        matrix.groupby(["ts_tissue", "ts_cell_type", "rna_scale"], observed=True)["rna_mean"]
        .rank(pct=True)
    )
else:
    n_missing = matrix["rna_rank"].isna().sum()
    if n_missing > 0:
        print(f"WARNING: {n_missing} rows with NaN rna_rank (filling via recompute)")
        mask = matrix["rna_rank"].isna()
        matrix.loc[mask, "rna_rank"] = (
            matrix[mask].groupby(["ts_tissue", "ts_cell_type", "rna_scale"], observed=True)["rna_mean"]
            .rank(pct=True)
        )
    print(f"Using pre-computed rna_rank (from full transcriptome, not IHC-filtered subset)")

matrix["is_brain"] = (matrix["rna_scale"] == "brain_atlas:X").astype(int)
matrix["mapping_mode"] = np.where(
    matrix["is_brain"] == 1, "brain_bin", "tabula_bridge"
)

# ===================================================================
# STEP 8: Quality filters
# ===================================================================
section("STEP 8: Quality filters")

n0 = len(matrix)

# Reliability (already filtered above, but double-check)
matrix = matrix[~matrix["Reliability"].isin(EXCLUDED_RELIABILITY)].copy()
print(f"After reliability filter: {len(matrix):,} (dropped {n0 - len(matrix):,})")

# Minimum pseudobulk cell count
n1 = len(matrix)
matrix = matrix[matrix["n_cells"] >= MIN_CELLS].copy()
print(f"After n_cells >= {MIN_CELLS}: {len(matrix):,} (dropped {n1 - len(matrix):,})")

# Drop rows with missing targets or RNA
n2 = len(matrix)
matrix = matrix.dropna(subset=["protein_score", "rna_rank", "rna_mean"]).copy()
print(f"After dropping NaN targets: {len(matrix):,} (dropped {n2 - len(matrix):,})")

# Flag near-empty tissues
tissue_gene_counts = matrix.groupby("ts_tissue")["ensembl_id"].nunique()
small_tissues = tissue_gene_counts[tissue_gene_counts < MIN_GENES_PER_TISSUE]
if len(small_tissues) > 0:
    print(f"\n Near-empty tissues (< {MIN_GENES_PER_TISSUE} genes):")
    for t, n in small_tissues.items():
        print(f"{t}: {n} genes --excluded")
    matrix = matrix[~matrix["ts_tissue"].isin(small_tissues.index)].copy()
    print(f"Rows after excluding small tissues: {len(matrix):,}")

# ===================================================================
# STEP 9: Column ordering
# ===================================================================
section("STEP 9: Final column ordering")

# Metadata -> targets -> RNA -> gene features -> external features
meta_cols = [
    "ensembl_id", "gene_symbol",
    "ts_tissue", "ts_cell_type", "rna_scale",
    "hpa_tissue", "ihc_tissue_name", "hpa_cell_type", "hpa_cell_bin",
    "n_cells", "Reliability",
    "Level", "protein_score", "y_bin", "y_ord",
    "rna_mean", "rna_rank",
    "is_brain", "mapping_mode",
    "n_hpa_celltypes_aggregated",
]

feature_cols = [c for c in ALL_FEATURES_V4 if c in matrix.columns]

all_ordered = meta_cols + feature_cols
remaining = [c for c in matrix.columns if c not in all_ordered]
final_order = [c for c in all_ordered if c in matrix.columns] + remaining
matrix = matrix[final_order]

section("STEP 10: Save outputs")

tag = f"v4_{date.today().isoformat()}_mincells{MIN_CELLS}"

out_parquet = ML_DIR / f"df_ml_{tag}.parquet"
matrix.to_parquet(out_parquet, index=False)
print(f"Parquet: {out_parquet}")


matrix.to_csv(out_csv, index=False)
print(f"CSV: {out_csv}")

# ===================================================================
# STEP 11: Data dictionary
# ===================================================================
section("STEP 11: Data dictionary")


def col_info(col):
    s = matrix[col]
    info = {
        "dtype": str(s.dtype),
        "missing": int(s.isna().sum()),
        "missing_frac": float(s.isna().mean()),
    }
    if pd.api.types.is_numeric_dtype(s):
        info.update({
            "min": float(np.nanmin(s.values)),
            "p50": float(np.nanmedian(s.values)),
            "p99": float(np.nanquantile(s.values, 0.99)),
            "max": float(np.nanmax(s.values)),
        })
    else:
        info.update({
            "n_unique": int(s.nunique(dropna=True)),
            "top_values": s.value_counts(dropna=True).head(10).to_dict(),
        })
    return info


lines = []
lines.append(f"# Master Feature Matrix Data Dictionary ({tag})")
lines.append("")
lines.append(f"- Rows: {matrix.shape[0]:,}")
lines.append(f"- Columns: {matrix.shape[1]}")
lines.append(f"- Unique genes: {matrix['ensembl_id'].nunique():,}")
lines.append(f"- Tissues: {matrix['ts_tissue'].nunique()}")
lines.append(f"- Cell types: {matrix['ts_cell_type'].nunique()}")
lines.append(f"- MIN_CELLS: {MIN_CELLS}")
lines.append(f"- MIN_GENES_PER_TISSUE: {MIN_GENES_PER_TISSUE}")
lines.append("")
lines.append("## Key columns")
lines.append("- `ensembl_id`: ENSG gene identifier (no version)")
lines.append("- `ts_tissue`, `ts_cell_type`: harmonised tissue/cell-type used on RNA side")
lines.append("- `protein_score`: IHC score mapped as Not detected=0, Low=1, Medium=2, High=3")
lines.append("- `y_bin`: binary target (protein_score > 0)")
lines.append("- `y_ord`: ordinal target (0-3)")
lines.append("- `rna_rank`: percentile rank of rna_mean within (tissue x cell_type x scale)")
lines.append("- `is_brain`: 1 if brain atlas source, else 0")
lines.append("- `n_hpa_celltypes_aggregated`: how many fine-grained HPA cell types were collapsed")
lines.append("")
lines.append("## All columns")

for c in matrix.columns:
    info = col_info(c)
    lines.append(f"### {c}")
    lines.append(f"- dtype: `{info['dtype']}`")
    lines.append(f"- missing: {info['missing']} ({info['missing_frac']:.3%})")
    if "min" in info:
        lines.append(f"- numeric: min={info['min']:.6g}, p50={info['p50']:.6g}, "
                     f"p99={info['p99']:.6g}, max={info['max']:.6g}")
    else:
        lines.append(f"- n_unique: {info['n_unique']}")
        lines.append(f"- top_values: {info['top_values']}")
    lines.append("")

out_md = ML_DIR / f"data_dictionary_{tag}.md"
out_md.write_text("\n".join(lines), encoding="utf-8")
print(f"Dictionary: {out_md}")

# ===================================================================
# Summary report
# ===================================================================
section("SUMMARY")

print(f"Final matrix: {matrix.shape[0]:,} rows x {matrix.shape[1]} columns")
print(f"Unique genes: {matrix['ensembl_id'].nunique():,}")
print(f"Tissues: {matrix['ts_tissue'].nunique()}")
print(f"Cell types: {matrix['ts_cell_type'].nunique()}")
print()

# Class balance
print("Target distribution:")
print(f"y_bin: {matrix['y_bin'].value_counts().to_dict()}")
print(f"y_ord: {matrix['protein_score'].value_counts().sort_index().to_dict()}")
print()

# RNA–protein correlation by source, infamous rho=0.4 apperas here first
for source, grp in matrix.groupby("rna_scale"):
    r = grp["rna_mean"].corr(grp["protein_score"], method="spearman")
    print(f"{source:35s}  Spearman r = {r:.3f}  (n={len(grp):,})")
print()

print("Feature coverage:")
for c in ALL_FEATURES_V4:
    if c in matrix.columns:
        pct = matrix[c].notna().mean() * 100
        flag = "" if pct > 90 else "  !" if pct > 50 else "  x"
        print(f"{c:35s}  {pct:5.1f}%{flag}")
    else:
        print(f"{c:35s}  NOT IN MATRIX")
