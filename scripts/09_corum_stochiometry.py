"""
Test the orphan subunit degradation hypothesis at proteome scale.

    Proteins that are part of obligate complexes are degraded when their
    binding partners are absent or lowly expressed in a given tissue
    (dosage balance / orphan subunit qc). This means that
    a gene's suppression rate should be higher in tissues where its complex
    partners are lowly expressed, independent of the focal gene's own RNA
    level.
"""

import sys
import warnings
from pathlib import Path


import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.config import ML_DIR, DATA_DIR, EXT_DIR, RES_DIR
from src.external_features import load_id_map
from src.utils import section
FIG_DIR = RES_DIR / "figures"
OUT_DIR = RES_DIR / "tables"


MIN_COMPLEX_SIZE = 3
MIN_TISSUES = 5
MIN_SUBUNITS_IN_ATLAS = 3
SEED = 42

# ===================================================================
# Load data
# ===================================================================
section("Load data")

parquet_files = sorted(ML_DIR.glob("df_ml_v4_*.parquet"))
if parquet_files:
    df = pd.read_parquet(parquet_files[-1])
    print(f"Master matrix: {df.shape}")
else:
    df = pd.read_csv(DATA_DIR / "master_feature_matrix.csv", low_memory=False)
    print(f"Master matrix: {df.shape} (CSV fallback)")

atlas = pd.read_csv(ML_DIR / "gene_discordance_profiles.csv")
print(f"Gene atlas: {len(atlas):,} genes")

# ID map
id_map_path = EXT_DIR / "ensembl_entrez_symbol_map.tsv"
if not id_map_path.exists():
    print(f"ERROR: ID map not found at {id_map_path}")
    sys.exit(1)

try:
    id_map = load_id_map(
        biomart_path=id_map_path if id_map_path.exists() else None,
    )
    print(f"ID map loaded: {len(id_map)} entries")
except FileNotFoundError:
    print("No ID mapping available. Some features will lack Ensembl IDs.")
    sys.exit(1)

sym_to_ensg = (
    id_map[["gene_symbol", "ensembl_id"]]
    .dropna()
    .drop_duplicates("gene_symbol")
    .set_index("gene_symbol")["ensembl_id"]
    .to_dict()
)
print(f"ID map: {len(sym_to_ensg):,} symbol -> ENSG mappings")
# ===================================================================
# Step 1: Parse CORUM, build full complex membership table
# ===================================================================
section("Step 1: Parse CORUM complex membership")

corum_path = EXT_DIR / "corum_human_complexes.txt"

if corum_path is None:
    print(f"ERROR: CORUM file not found in {EXT_DIR}")
    sys.exit(1)

corum_raw = pd.read_csv(corum_path, sep="\t", encoding="utf-8",
                        on_bad_lines="skip")


subunit_col = "subunits_gene_name"
name_col = "complex_name"
id_col = "complex_id"


if subunit_col is None:
    print(f"ERROR: subunit column is not in the file. Columns: {list(corum_raw.columns)}")
    sys.exit(1)

if name_col is None:
    print(f"ERROR: name column is not in the file. Columns: {list(corum_raw.columns)}")
    sys.exit(1)

if id_col is None:
    print(f"ERROR: complex ID column is not in the file. Columns: {list(corum_raw.columns)}")
    sys.exit(1)


organism_col = "organism"
if organism_col:
    corum_raw = corum_raw[
        corum_raw[organism_col].str.contains("Human",
                                             case=False, na=False)
    ].copy()

print(f"Human complexes: {len(corum_raw):,}")

# Build complex -> subunits mapping
complexes = []
for i, row in corum_raw.iterrows():
    subunits_str = str(row[subunit_col])
    if not subunits_str or subunits_str == "nan":
        continue
    subunits = [s.strip() for s in subunits_str.split(";") if s.strip()]
    subunits = list(set(subunits))  # deduplicate within complex
    if len(subunits) < MIN_COMPLEX_SIZE:
        continue

    subunits_ensg = [sym_to_ensg[s] for s in subunits if s in sym_to_ensg]
    subunits_ensg = [e for e in subunits_ensg if e and e != "nan"]

    complexes.append({
        "complex_idx": i,
        "complex_name": str(row[name_col]) if name_col else f"complex_{i}",
        "complex_id": str(row[id_col]) if id_col else str(i),
        "n_subunits_total": len(subunits),
        "n_subunits_mapped": len(subunits_ensg),
        "subunits_symbol": subunits,
        "subunits_ensg": subunits_ensg,
    })

print(f"Complexes with >={MIN_COMPLEX_SIZE} subunits: {len(complexes):,}")
total_genes_in_complexes = len(
    set(e for c in complexes for e in c["subunits_ensg"])
)
print(f"Unique genes across all complexes: {total_genes_in_complexes:,}")

# ===================================================================
# Step 2: Build per-tissue RNA rank and detection tables
# ===================================================================
section("Step 2: Build tissue-level expression and detection tables")

# Per-gene, per-tissue mean RNA rank (across cell types within tissue)
rna_tissue = (
    df.groupby(["ensembl_id", "ts_tissue"])["rna_rank"]
    .mean()
    .unstack("ts_tissue")
)

det_tissue = (
    df.groupby(["ensembl_id", "ts_tissue"])["y_bin"]
    .mean()
    .unstack("ts_tissue")
)

# Per-gene, per-tissue suppression rate
# (fraction of obs in that tissue where discord_cat == 'suppressed')

atlas_for_merging = atlas[['ensembl_id', 'gene_class']]
df_for_discord = df.merge(atlas_for_merging, on="ensembl_id")


supp_tissue = (
        df_for_discord.groupby(["ensembl_id", "ts_tissue"])
        .apply(lambda g: (g["gene_class"] == "consistently_suppressed").mean())
        .unstack("ts_tissue")
    )

tissues = rna_tissue.columns.tolist()
print(f"Tissues: {len(tissues)}")
print(f"Genes with RNA data: {len(rna_tissue):,}")
print(f"Genes with detection data: {len(det_tissue):,}")

# Atlas genes in master matrix
atlas_genes = set(df["ensembl_id"].unique())

# ===================================================================
# Step 3: Stoichiometry test complex by complex
# ===================================================================
section("Step 3: Stoichiometry test across complexes")

complex_results = []
gene_results = []

n_tested = 0
n_skipped_coverage = 0
n_skipped_variance = 0

for cplx in complexes:
    subunits = [e for e in cplx["subunits_ensg"] if e in atlas_genes]

    if len(subunits) < MIN_SUBUNITS_IN_ATLAS:
        n_skipped_coverage += 1
        continue

    subunit_rhos = []
    subunit_records = []

    for focal_gene in subunits:
        partners = [g for g in subunits if g != focal_gene]
        if len(partners) < 2:
            continue

        partner_rna_rows = rna_tissue.reindex(partners)
        partner_rna_mean = partner_rna_rows.mean(axis=0)

        if focal_gene not in det_tissue.index:
            continue
        focal_det = det_tissue.loc[focal_gene]

        # Only use tissues where both focal and partners have data
        common_tissues = (
            partner_rna_mean.dropna().index
            .intersection(focal_det.dropna().index)
        )

        if len(common_tissues) < MIN_TISSUES:
            n_skipped_variance += 1
            continue

        x = partner_rna_mean[common_tissues].values
        y = focal_det[common_tissues].values

        # Need variance in both
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            n_skipped_variance += 1
            continue

        rho, p = spearmanr(x, y)
        n_tested += 1

        # Also compute for suppression rate
        if focal_gene in supp_tissue.index:
            focal_supp = supp_tissue.loc[focal_gene]
            common_supp = (
                partner_rna_mean.dropna().index
                .intersection(focal_supp.dropna().index)
            )
            if len(common_supp) >= MIN_TISSUES:
                x_s = partner_rna_mean[common_supp].values
                y_s = focal_supp[common_supp].values
                if np.std(x_s) > 1e-6 and np.std(y_s) > 1e-6:
                    rho_supp, p_supp = spearmanr(x_s, y_s)
                else:
                    rho_supp, p_supp = np.nan, np.nan
            else:
                rho_supp, p_supp = np.nan, np.nan
        else:
            rho_supp, p_supp = np.nan, np.nan

        subunit_rhos.append(rho)

        gene_symbol = df.loc[
            df["ensembl_id"] == focal_gene, "gene_symbol"
        ].iloc[0] if focal_gene in df["ensembl_id"].values else focal_gene

        # Get gene class
        gene_class = atlas.loc[
            atlas["ensembl_id"] == focal_gene, "gene_class"
        ].values
        gene_class = gene_class[0] if len(gene_class) > 0 else "unknown"

        subunit_records.append({
            "complex_name": cplx["complex_name"],
            "complex_id": cplx["complex_id"],
            "n_subunits_total": cplx["n_subunits_total"],
            "n_subunits_in_atlas": len(subunits),
            "n_partners": len(partners),
            "ensembl_id": focal_gene,
            "gene_symbol": gene_symbol,
            "gene_class": gene_class,
            "rho_partner_rna_vs_detection": rho,
            "p_partner_rna_vs_detection": p,
            "rho_partner_rna_vs_suppression": rho_supp,
            "p_partner_rna_vs_suppression": p_supp,
            "n_tissues": len(common_tissues),
        })

    if len(subunit_rhos) < 2:
        continue

    gene_results.extend(subunit_records)

    # Complex-level summary
    mean_rho = np.mean(subunit_rhos)
    complex_results.append({
        "complex_name": cplx["complex_name"],
        "complex_id": cplx["complex_id"],
        "n_subunits_total": cplx["n_subunits_total"],
        "n_subunits_tested": len(subunit_rhos),
        "mean_rho": mean_rho,
        "frac_positive_rho": np.mean([r > 0 for r in subunit_rhos]),
        "min_rho": np.min(subunit_rhos),
        "max_rho": np.max(subunit_rhos),
    })

print(f"\nGene-complex pairs tested: {n_tested:,}")
print(f"Skipped (low atlas coverage): {n_skipped_coverage:,}")
print(f"Skipped (insufficient variance/tissues): {n_skipped_variance:,}")
print(f"Complexes with results: {len(complex_results):,}")
print(f"Gene-complex records: {len(gene_results):,}")

complex_df = pd.DataFrame(complex_results)
gene_df = pd.DataFrame(gene_results)

# ===================================================================
# Step 4: Statistical test: is mean rho significantly > 0?
# ===================================================================
section("Step 4: Statistical testing")

# One-sample t-test: is the distribution of rho values shifted above 0?
rhos_all = gene_df["rho_partner_rna_vs_detection"].dropna().values
t_stat, p_ttest = ttest_1samp(rhos_all, 0)
mean_rho_all = np.mean(rhos_all)
frac_positive = np.mean(rhos_all > 0)

print(f"Gene-complex pair rho distribution:")
print(f"n = {len(rhos_all):,}")
print(f"Mean r = {mean_rho_all:.4f}  (expected positive under hypothesis)")
print(f"Fraction positive rho: {frac_positive:.3f}")
print(f"One-sample t-test vs 0:  t = {t_stat:.3f},  p = {p_ttest:.2e}")

# Complex-level test
complex_rhos = complex_df["mean_rho"].dropna().values
t_cplx, p_cplx = ttest_1samp(complex_rhos, 0)
frac_cplx_pos = np.mean(complex_rhos > 0)
print(f"\nComplex-level mean rho distribution:")
print(f"n complexes = {len(complex_rhos):,}")
print(f"Mean complex rho = {np.mean(complex_rhos):.4f}")
print(f"Fraction complexes with positive mean rho: {frac_cplx_pos:.3f}")
print(f"One-sample t-test vs 0:  t = {t_cplx:.3f},  p = {p_cplx:.2e}")

# ===================================================================
# Step 5: Permutation control
# ===================================================================
section("Step 5: Permutation control (shuffle partner assignments)")

rng = np.random.RandomState(SEED)
N_PERM = 500
perm_mean_rhos = []

all_ensg = list(rna_tissue.index)

print(f"Running {N_PERM} permutations (shuffling partner gene identities)...")
for perm_i in range(N_PERM):
    perm_rhos = []

    for record in gene_results:
        n_partners = record["n_partners"]
        focal = record["ensembl_id"]

        # Random partners from all genes
        random_partners = rng.choice(
            [g for g in all_ensg if g != focal],
            size=min(n_partners, len(all_ensg) - 1),
            replace=False,
        )

        partner_rna_rows = rna_tissue.reindex(random_partners)
        partner_rna_mean = partner_rna_rows.mean(axis=0)

        if focal not in det_tissue.index:
            continue
        focal_det = det_tissue.loc[focal]

        common = (
            partner_rna_mean.dropna().index
            .intersection(focal_det.dropna().index)
        )
        if len(common) < MIN_TISSUES:
            continue

        x = partner_rna_mean[common].values
        y = focal_det[common].values
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            continue

        rho, _ = spearmanr(x, y)
        perm_rhos.append(rho)

    if perm_rhos:
        perm_mean_rhos.append(np.mean(perm_rhos))

perm_mean_rhos = np.array(perm_mean_rhos)
perm_p = np.mean(perm_mean_rhos >= mean_rho_all)

print(f"Permutation null mean rho: {np.mean(perm_mean_rhos):.4f} +/- "
      f"{np.std(perm_mean_rhos):.4f}")
print(f"Observed mean rho: {mean_rho_all:.4f}")
print(f"Permutation p-value: {perm_p:.4f}")
print(f"Effect size vs null: "
      f"{(mean_rho_all - np.mean(perm_mean_rhos)) / np.std(perm_mean_rhos):.2f} SD")

np.save(OUT_DIR / "perm_mean_array.npy", perm_mean_rhos)
np.save(OUT_DIR / "perm_array.npy", perm_rhos)
np.save(OUT_DIR / "rhos_all.npy", rhos_all)
np.save(OUT_DIR / "complex_rhos.npy", complex_rhos)

# ===================================================================
# Step 6: By gene class breakdown
# ===================================================================
section("Step 6: Stoichiometry effect by gene class")

for gc in ["consistently_concordant", "variable", "consistently_suppressed"]:
    sub = gene_df[gene_df["gene_class"] == gc]["rho_partner_rna_vs_detection"].dropna()
    if len(sub) < 10:
        continue
    t, p = ttest_1samp(sub.values, 0)
    print(f"  {gc:<30s}  n={len(sub):>5,}  "
          f"mean rho={sub.mean():+.4f}  p={p:.2e}  "
          f"frac_pos={np.mean(sub > 0):.3f}")

# ===================================================================
# Step 7: Top complexes and genes
# ===================================================================
section("Step 7: Top complexes and genes")

print("Top 15 complexes with strongest orphan subunit signal (mean rho):")
top_cplx = complex_df.nlargest(15, "mean_rho")
print(top_cplx[["complex_name", "n_subunits_total", "n_subunits_tested",
                "mean_rho", "frac_positive_rho"]].to_string(index=False))

print("\nBottom 10 complexes (weakest / negative signal):")
bot_cplx = complex_df.nsmallest(10, "mean_rho")
print(bot_cplx[["complex_name", "n_subunits_total",
                "mean_rho"]].to_string(index=False))

print("\nTop 20 gene-complex pairs with strongest orphan subunit effect:")
top_genes = gene_df.nlargest(20, "rho_partner_rna_vs_detection")
print(top_genes[["gene_symbol", "complex_name", "gene_class",
                 "rho_partner_rna_vs_detection",
                 "n_tissues"]].to_string(index=False))

complex_df.to_csv(
    OUT_DIR / "corum_stoichiometry_complexes.csv", index=False
)
gene_df.to_csv(
    OUT_DIR / "corum_stoichiometry_genes.csv", index=False
)

# ===================================================================
# Step 9: Figures
# ===================================================================
section("Generating figures")

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

# --- Panel A: Distribution of gene-complex ρ values vs permutation null ---
ax = axes[0, 0]
ax.hist(rhos_all, bins=60, density=True, alpha=0.7, color="steelblue",
        edgecolor="white", label=f"Observed (n={len(rhos_all):,})")
ax.hist(perm_mean_rhos, bins=30, density=True, alpha=0.6, color="gray",
        edgecolor="white", label=f"Permutation null (n={len(perm_mean_rhos):,})")
ax.axvline(0, color="black", linewidth=1, linestyle="-", alpha=0.5)
ax.axvline(mean_rho_all, color="steelblue", linewidth=2, linestyle="--",
           label=f"Observed mean ρ = {mean_rho_all:.3f}")
ax.axvline(np.mean(perm_mean_rhos), color="gray", linewidth=2,
           linestyle="--", label=f"Null mean ρ = {np.mean(perm_mean_rhos):.3f}")
ax.set_xlabel("Spearman ρ (partner RNA rank vs focal gene detection)", fontsize=10)
ax.set_ylabel("Density", fontsize=10)
ax.set_title(
    f"Orphan subunit signal: ρ distribution vs permutation null\n"
    f"p(permutation) = {perm_p:.4f}  |  t-test p = {p_ttest:.2e}",
    fontsize=10,
)
ax.legend(fontsize=8)

# --- Panel B: Complex-level mean rho histogram ---
ax = axes[0, 1]
ax.hist(complex_rhos, bins=40, color="steelblue", edgecolor="white",
        alpha=0.8)
ax.axvline(0, color="black", linewidth=1, linestyle="-", alpha=0.5)
ax.axvline(np.mean(complex_rhos), color="darkblue", linewidth=2,
           linestyle="--",
           label=f"Mean = {np.mean(complex_rhos):.3f}\n"
                 f"Frac > 0 = {frac_cplx_pos:.2f}")
ax.set_xlabel("Mean Spearman ρ per complex", fontsize=10)
ax.set_ylabel("Number of complexes", fontsize=10)
ax.set_title(
    f"Complex-level orphan subunit signal\n"
    f"(n = {len(complex_rhos):,} complexes,  "
    f"t-test p = {p_cplx:.2e})",
    fontsize=10,
)
ax.legend(fontsize=9)

# --- Panel C: ρ by gene class ---
ax = axes[1, 0]
gc_plot_order = ["consistently_concordant", "variable",
                 "consistently_suppressed"]
gc_colors_plot = {"consistently_concordant": "#2ecc71",
                  "variable": "#3498db",
                  "consistently_suppressed": "#e74c3c"}
gc_labels_plot = {"consistently_concordant": "Concordant",
                  "variable": "Variable",
                  "consistently_suppressed": "Suppressed"}

parts = ax.violinplot(
    [
        gene_df[gene_df["gene_class"] == gc]
        ["rho_partner_rna_vs_detection"].dropna().values
        for gc in gc_plot_order
        if gc in gene_df["gene_class"].values
    ],
    positions=range(len(gc_plot_order)),
    showmedians=True,
    showextrema=True,
)
for i, (pc_item, gc) in enumerate(zip(parts["bodies"], gc_plot_order)):
    pc_item.set_facecolor(gc_colors_plot.get(gc, "steelblue"))
    pc_item.set_alpha(0.7)

ax.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.5)
ax.set_xticks(range(len(gc_plot_order)))
ax.set_xticklabels(
    [gc_labels_plot.get(gc, gc) for gc in gc_plot_order], fontsize=10
)
ax.set_ylabel("Spearman ρ (partner RNA vs focal detection)", fontsize=10)
ax.set_title("Orphan subunit signal by gene class", fontsize=10)

# Add mean annotations
for i, gc in enumerate(gc_plot_order):
    sub = gene_df[gene_df["gene_class"] == gc][
        "rho_partner_rna_vs_detection"
    ].dropna()
    if len(sub) > 0:
        ax.text(i, sub.mean() + 0.02, f"μ={sub.mean():.3f}",
                ha="center", fontsize=8, fontweight="bold")

# --- Panel D: Top complexes bar ---
ax = axes[1, 1]
top15 = complex_df.nlargest(15, "mean_rho").sort_values("mean_rho")
bar_colors_top = [
    "#e74c3c" if r < 0 else "#2ecc71" if r > 0.3 else "#f39c12"
    for r in top15["mean_rho"]
]
ax.barh(
    range(len(top15)),
    top15["mean_rho"],
    color=bar_colors_top, edgecolor="white", linewidth=0.4,
)
# Truncate long complex names
names_trunc = [
    n[:35] + "…" if len(n) > 35 else n
    for n in top15["complex_name"]
]
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(names_trunc, fontsize=7)
ax.axvline(0, color="black", linewidth=0.8)
ax.axvline(np.mean(complex_rhos), color="navy", linewidth=1.5,
           linestyle="--", alpha=0.6,
           label=f"Mean all complexes = {np.mean(complex_rhos):.3f}")
ax.set_xlabel("Mean Spearman ρ", fontsize=10)
ax.set_title("Top 15 complexes: orphan subunit effect", fontsize=10)
ax.legend(fontsize=8)

plt.suptitle(
    "CORUM stoichiometry test: orphan subunit degradation across human tissues\n"
    "Hypothesis: partner co-expression predicts focal subunit protein detection",
    fontsize=12, y=1.01,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_corum_stoichiometry.png",
            dpi=300, bbox_inches="tight")
plt.close()

# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")

print("CORUM Stoichiometry Test Orphan Subunit Degradation")
print("=" * 60)
print(f"Complexes tested: {len(complex_df):,}")
print(f"Gene-complex pairs tested: {len(gene_df):,}")
print(f"Unique focal genes: {gene_df['ensembl_id'].nunique():,}")
print(f"Mean rho (partner RNA -> focal detection):  {mean_rho_all:+.4f}")
print(f"Fraction gene-complex pairs rho > 0: {frac_positive:.3f}")
print(f"One-sample t-test (vs 0):  t={t_stat:.3f}, p={p_ttest:.2e}")
print(f"Permutation p-value: {perm_p:.4f}")
print(f"Effect size vs null:        "
      f"{(mean_rho_all - np.mean(perm_mean_rhos)) / np.std(perm_mean_rhos):.2f} SD")

