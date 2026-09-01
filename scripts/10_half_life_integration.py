"""
Half-life integration: where in the central dogma does suppression occur?

  If suppressed genes have shorter protein half-lives than concordant genes,
  suppression reflects rapid degradation (protein is made but destroyed).
  If there's NO difference, it points to translational block (protein never
  efficiently made).

Adding mRNA half-life gives a three-way decomposition:
    1. mRNA unstable -> transcriptional / mRNA QC layer
    2. mRNA stable, protein unstable -> post-translational degradation
    3. Both stable -> translational block (ribosome-level)

Data sources (data come from published datasets):
  Protein half-life: Mathieson et al. 2018 (Nature Communications)
    - Proteome-wide half-lives in non-dividing human cells

  mRNA half-life: RNADecayCafe (bioRxiv 2025)
    - Uniformly processed atlas across 11 human cell lines, 15 datasets
    - Continuous half-life estimates

"""

import sys
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, kruskal, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ML_DIR, EXT_DIR, RES_DIR, DATA_DIR
from src.utils import section, cohens_d

FIG_DIR = RES_DIR / "figures"
OUT_DIR = RES_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)

HEMATOPOIETIC_LINES = {"K562", "MOLM", "MV411", "Nalm6"}
DROP_SECRETED_SUPPRESSED = False

# ===================================================================
# Load atlas gene classifications
# ===================================================================
section("Load atlas data")

atlas = pd.read_csv(ML_DIR / "gene_discordance_profiles.csv")
print(f"Gene atlas: {len(atlas):,} genes")
print(f"Gene classes: {atlas['gene_class'].value_counts().to_dict()}")

main_classes = ["consistently_concordant", "variable", "consistently_suppressed"]
atlas_main = atlas[atlas["gene_class"].isin(main_classes)].copy()
print(f"Genes in main classes: {len(atlas_main):,}")


if DROP_SECRETED_SUPPRESSED:
    list_g = pd.read_csv(DATA_DIR / "list_secreted_suppressed.csv")["ensembl_id"].tolist()
    atlas_main = atlas_main[~atlas_main['ensembl_id'].isin(list_g)]

# ===================================================================
# PART 1: Protein half-life
# ===================================================================

section("Part 1: Protein half-life")

prot_hl = pd.read_csv(EXT_DIR / "half_life_protein.csv")
print(f"Raw protein half-life table: {prot_hl.shape}")

hl_cols = [c for c in prot_hl.columns
           if c.endswith("half_life") and "Mouse" not in c]
qual_cols = [c for c in prot_hl.columns
             if c.endswith("dataQual") and "Mouse" not in c]

print(f"Human half-life columns ({len(hl_cols)}):")
for c in hl_cols:
    print(f" {c}")

records = []
for _, row in prot_hl.iterrows():
    gene = row["gene_name"]
    values_good, values_all = [], []
    for hl_col, qual_col in zip(hl_cols, qual_cols):
        hl_val = row[hl_col]
        qual_val = row[qual_col]
        if pd.isna(hl_val) or pd.isna(qual_val):
            continue
        try:
            hl_num = float(hl_val)
        except (ValueError, TypeError):
            continue
        if np.isnan(hl_num):
            continue
        values_all.append(hl_num)
        if qual_val == "good":
            values_good.append(hl_num)

    if not values_all:
        continue

    records.append({
        "gene_symbol": gene,
        "protein_hl_median_good": np.median(values_good) if values_good else np.nan,
        "protein_hl_median_all": np.median(values_all),
        "protein_hl_mean_all": np.mean(values_all),
        "n_replicates_good": len(values_good),
        "n_replicates_all": len(values_all),
    })

prot_df = pd.DataFrame(records)
print(f"Genes with any human protein half-life: {len(prot_df):,}")
print(f"Genes with >=1 good-quality replicate: "
      f"{prot_df['n_replicates_good'].gt(0).sum():,}")

prot_merged = atlas_main.merge(prot_df, on="gene_symbol", how="inner")
print(f"Genes matched to atlas (main classes): {len(prot_merged):,}")
print(f"Per class: {prot_merged['gene_class'].value_counts().to_dict()}")

prot_merged["log2_protein_hl"] = np.log2(prot_merged["protein_hl_median_all"])
prot_merged["log2_protein_hl_good"] = np.log2(prot_merged["protein_hl_median_good"])


section("Protein half-life: statistical comparisons (all replicates)")

conc = prot_merged.loc[
    prot_merged["gene_class"] == "consistently_concordant", "log2_protein_hl"
].dropna()
supp = prot_merged.loc[
    prot_merged["gene_class"] == "consistently_suppressed", "log2_protein_hl"
].dropna()
var = prot_merged.loc[
    prot_merged["gene_class"] == "variable", "log2_protein_hl"
].dropna()

print(f"Concordant:  n={len(conc):,}  median={2 ** conc.median():.1f}h  "
      f"mean={2 ** conc.mean():.1f}h")
print(f"Variable:    n={len(var):,}  median={2 ** var.median():.1f}h  "
      f"mean={2 ** var.mean():.1f}h")
print(f"Suppressed:  n={len(supp):,}  median={2 ** supp.median():.1f}h  "
      f"mean={2 ** supp.mean():.1f}h")

stat_kw, p_kw = kruskal(conc, var, supp)
print(f"\nKruskal-Wallis (3 classes): H={stat_kw:.2f}, p={p_kw:.2e}")

for label_a, a, label_b, b in [
    ("concordant", conc, "suppressed", supp),
    ("concordant", conc, "variable", var),
    ("variable", var, "suppressed", supp),
]:
    stat_u, p_u = mannwhitneyu(a, b, alternative="two-sided")
    d = cohens_d(a, b)
    print(f"  {label_a} vs {label_b}: U={stat_u:.0f}, p={p_u:.2e}, Cohen's d={d:.3f}")

prot_with_sr = prot_merged.dropna(subset=["log2_protein_hl", "suppression_rate"])
rho_sr, p_sr = spearmanr(prot_with_sr["suppression_rate"],
                         prot_with_sr["log2_protein_hl"])
print(f"\nSpearman rho (suppression_rate vs log2 protein HL): "
      f"rho={rho_sr:.3f}, p={p_sr:.2e}, n={len(prot_with_sr):,}")

rho_pc, p_pc = spearmanr(prot_with_sr["protein_confidence"],
                         prot_with_sr["log2_protein_hl"])
print(f"Spearman rho (protein_confidence vs log2 protein HL): "
      f"rho={rho_pc:.3f}, p={p_pc:.2e}")

print("\n--- Sensitivity: good-quality replicates only ---")
conc_g = prot_merged.loc[
    prot_merged["gene_class"] == "consistently_concordant", "log2_protein_hl_good"
].dropna()
supp_g = prot_merged.loc[
    prot_merged["gene_class"] == "consistently_suppressed", "log2_protein_hl_good"
].dropna()
var_g = prot_merged.loc[
    prot_merged["gene_class"] == "variable", "log2_protein_hl_good"
].dropna()

if len(conc_g) > 10 and len(supp_g) > 10:
    print(f"Concordant: n={len(conc_g):,}  median={2 ** conc_g.median():.1f}h")
    print(f"Variable:   n={len(var_g):,}  median={2 ** var_g.median():.1f}h")
    print(f"Suppressed: n={len(supp_g):,}  median={2 ** supp_g.median():.1f}h")
    stat_u, p_u = mannwhitneyu(conc_g, supp_g, alternative="two-sided")
    d = cohens_d(conc_g, supp_g)
    print(f"Concordant vs Suppressed: U={stat_u:.0f}, p={p_u:.2e}, d={d:.3f}")

prot_merged.to_csv(OUT_DIR / "A6_halflife_protein.csv", index=False)

# ===================================================================
# PART 2: mRNA half-life
# ===================================================================
section("Part 2: mRNA half-life")
rnadc_path = EXT_DIR / "rnadecaycafe.csv"

if not rnadc_path.exists():
    raise FileNotFoundError("rnadecaycafe file is not found.")

mrna_long = pd.read_csv(rnadc_path)
print(f"Raw table: {mrna_long.shape}")
print(f"Columns: {list(mrna_long.columns)}")
print(f"Unique cell lines: {sorted(mrna_long['cell_line'].unique())}")
print(f"Unique genes: {mrna_long['feature_ID'].nunique():,}")


n_before = len(mrna_long)
expr_mask = (mrna_long["avg_RPKM_total"] > 0) | (mrna_long["avg_RPKM_3pend"] > 0)
mrna_long = mrna_long.loc[expr_mask].copy()
print(f"\nExpression filter: {n_before:,} -> {len(mrna_long):,} rows "
      f"(dropped {n_before - len(mrna_long):,} with zero expression)")

HL_COL = "avg_donorm_halflife"
if HL_COL not in mrna_long.columns:
    print(f"WARNING: {HL_COL} not found, falling back to avg_halflife")
    HL_COL = "avg_halflife"

mrna_long = mrna_long.dropna(subset=[HL_COL])
mrna_long = mrna_long.loc[mrna_long[HL_COL] > 0].copy()
print(f"Rows with valid {HL_COL}: {len(mrna_long):,}")
mrna_long["log2_mrna_hl"] = np.log2(mrna_long[HL_COL])

def aggregate_gene(grp):
    all_hls = grp[HL_COL]
    hem = grp.loc[grp["cell_line"].isin(HEMATOPOIETIC_LINES), HL_COL]
    return pd.Series({
        "mrna_hl_median_all": all_hls.median(),
        "mrna_hl_mean_all": all_hls.mean(),
        "mrna_hl_std_all": all_hls.std(),
        "mrna_hl_median_hem": hem.median() if len(hem) > 0 else np.nan,
        "n_cell_lines": len(grp),
        "n_hem_cell_lines": len(hem),
    })


mrna_gene = (
    mrna_long.groupby("feature_ID")
    .apply(aggregate_gene)
    .reset_index()
    .rename(columns={"feature_ID": "gene_symbol"})
)
print(f"\nUnique genes aggregated: {len(mrna_gene):,}")
print(f"Mean cell lines per gene: {mrna_gene['n_cell_lines'].mean():.1f}")
print(f"Genes covered in >=1 hematopoietic line: "
      f"{(mrna_gene['n_hem_cell_lines'] > 0).sum():,}")

# --- Merge with atlas ---
mrna_merged = atlas_main.merge(mrna_gene, on="gene_symbol", how="inner")
print(f"\nGenes matched to atlas (main classes): {len(mrna_merged):,}")
print(f"Per class: {mrna_merged['gene_class'].value_counts().to_dict()}")

mrna_merged["log2_mrna_hl_all"] = np.log2(mrna_merged["mrna_hl_median_all"])
mrna_merged["log2_mrna_hl_hem"] = np.log2(mrna_merged["mrna_hl_median_hem"])

# --- Analysis 2a: all cell lines ---
section("mRNA half-life: all cell lines (cross-line median)")

conc_m = mrna_merged.loc[
    mrna_merged["gene_class"] == "consistently_concordant", "log2_mrna_hl_all"
].dropna()
supp_m = mrna_merged.loc[
    mrna_merged["gene_class"] == "consistently_suppressed", "log2_mrna_hl_all"
].dropna()
var_m = mrna_merged.loc[
    mrna_merged["gene_class"] == "variable", "log2_mrna_hl_all"
].dropna()

print(f"Concordant:  n={len(conc_m):,}  median={2 ** conc_m.median():.2f}h  "
      f"mean={2 ** conc_m.mean():.2f}h")
print(f"Variable:    n={len(var_m):,}  median={2 ** var_m.median():.2f}h  "
      f"mean={2 ** var_m.mean():.2f}h")
print(f"Suppressed:  n={len(supp_m):,}  median={2 ** supp_m.median():.2f}h  "
      f"mean={2 ** supp_m.mean():.2f}h")

if len(conc_m) > 10 and len(supp_m) > 10:
    stat_kw, p_kw = kruskal(conc_m, var_m, supp_m)
    print(f"\nKruskal-Wallis (3 classes): H={stat_kw:.2f}, p={p_kw:.2e}")

    for la, a, lb, b in [
        ("concordant", conc_m, "suppressed", supp_m),
        ("concordant", conc_m, "variable", var_m),
        ("variable", var_m, "suppressed", supp_m),
    ]:
        stat_u, p_u = mannwhitneyu(a, b, alternative="two-sided")
        d = cohens_d(a, b)
        print(f"  {la} vs {lb}: U={stat_u:.0f}, p={p_u:.2e}, d={d:.3f}")

    mrna_aligned = mrna_merged.dropna(subset=["suppression_rate", "log2_mrna_hl_all"])
    rho_m, p_m = spearmanr(mrna_aligned["suppression_rate"],
                           mrna_aligned["log2_mrna_hl_all"])
    print(f"\nSpearman rho (suppression_rate vs log2 mRNA HL): "
          f"rho={rho_m:.3f}, p={p_m:.2e}, n={len(mrna_aligned):,}")

# --- Analysis 2b: hematopoietic lines only ---
section("mRNA half-life: hematopoietic lines only (sensitivity)")

conc_h = mrna_merged.loc[
    mrna_merged["gene_class"] == "consistently_concordant", "log2_mrna_hl_hem"
].dropna()
supp_h = mrna_merged.loc[
    mrna_merged["gene_class"] == "consistently_suppressed", "log2_mrna_hl_hem"
].dropna()
var_h = mrna_merged.loc[
    mrna_merged["gene_class"] == "variable", "log2_mrna_hl_hem"
].dropna()

print(f"Concordant:  n={len(conc_h):,}  median={2 ** conc_h.median():.2f}h")
print(f"Variable:    n={len(var_h):,}  median={2 ** var_h.median():.2f}h")
print(f"Suppressed:  n={len(supp_h):,}  median={2 ** supp_h.median():.2f}h")

if len(conc_h) > 10 and len(supp_h) > 10:
    stat_u, p_u = mannwhitneyu(conc_h, supp_h, alternative="two-sided")
    d_h = cohens_d(conc_h, supp_h)
    print(f"\nConcordant vs Suppressed (hematopoietic): "
          f"U={stat_u:.0f}, p={p_u:.2e}, d={d_h:.3f}")

# --- Analysis 2c: per-cell-line consistency ---
section("mRNA half-life: per-cell-line comparison (consistency check)")

# Build a long-format DataFrame: gene x cell_line x class
per_line_rows = []
for cl in sorted(mrna_long["cell_line"].unique()):
    sub = mrna_long.loc[mrna_long["cell_line"] == cl,
    ["feature_ID", "log2_mrna_hl"]]
    sub = sub.rename(columns={"feature_ID": "gene_symbol"})
    joined = atlas_main[["gene_symbol", "gene_class"]].merge(
        sub, on="gene_symbol", how="inner"
    )
    for gc in main_classes:
        vals = joined.loc[joined["gene_class"] == gc, "log2_mrna_hl"]
        if len(vals) > 0:
            per_line_rows.append({
                "cell_line": cl,
                "gene_class": gc,
                "n": len(vals),
                "median_hl_h": 2 ** vals.median(),
                "mean_log2": vals.mean(),
            })

    conc_cl = joined.loc[joined["gene_class"] == "consistently_concordant",
    "log2_mrna_hl"]
    supp_cl = joined.loc[joined["gene_class"] == "consistently_suppressed",
    "log2_mrna_hl"]
    if len(conc_cl) > 10 and len(supp_cl) > 10:
        _, p_cl = mannwhitneyu(conc_cl, supp_cl, alternative="two-sided")
        d_cl = cohens_d(conc_cl, supp_cl)
        hem_flag = "*" if cl in HEMATOPOIETIC_LINES else " "
        print(f"{hem_flag} {cl:<10s}  conc_med={2 ** conc_cl.median():.2f}h  "
              f"supp_med={2 ** supp_cl.median():.2f}h  "
              f"d={d_cl:+.3f}  p={p_cl:.2e}  "
              f"(n_conc={len(conc_cl)}, n_supp={len(supp_cl)})")

per_line_df = pd.DataFrame(per_line_rows)

mrna_merged.to_csv(OUT_DIR / "A6_halflife_mRNA.csv", index=False)
print(f"\nSaved: A6_halflife_mRNA.csv ({len(mrna_merged)} genes)")

# ===================================================================
# PART 3: Figures
# ===================================================================
section("Figures")

CLASS_ORDER = ["consistently_concordant", "variable", "consistently_suppressed"]
CLASS_LABELS = {
    "consistently_concordant": "Concordant",
    "variable": "Variable",
    "consistently_suppressed": "Suppressed",
}
CLASS_COLORS = {
    "consistently_concordant": "#2ecc71",
    "variable": "#f39c12",
    "consistently_suppressed": "#e74c3c",
}

has_mrna = len(mrna_merged) > 0 and len(supp_m) > 10
has_hem = len(supp_h) > 10

# --- Figure A6: protein HL - mRNA HL (all) - mRNA HL (hematopoietic) ---
n_panels = 1 + (1 if has_mrna else 0) + (1 if has_hem else 0)
fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5.5))
if not isinstance(axes, np.ndarray):
    axes = [axes]
axes = list(axes)


def draw_violin(ax, df, col, title):
    plot_data = []
    for gc in CLASS_ORDER:
        vals = df.loc[df["gene_class"] == gc, col].dropna()
        for v in vals:
            plot_data.append({"Gene class": CLASS_LABELS[gc],
                              "log₂ half-life (h)": v})
    if not plot_data:
        return
    sns.violinplot(
        data=pd.DataFrame(plot_data), x="Gene class", y="log₂ half-life (h)",
        order=[CLASS_LABELS[gc] for gc in CLASS_ORDER],
        palette=[CLASS_COLORS[gc] for gc in CLASS_ORDER],
        ax=ax, inner="box", cut=0, linewidth=1,
    )
    for i, gc in enumerate(CLASS_ORDER):
        vals = df.loc[df["gene_class"] == gc, col].dropna()
        if len(vals) > 0:
            ax.text(i, ax.get_ylim()[1] * 0.97,
                    f"n={len(vals):,}\nmed={2 ** vals.median():.1f}h",
                    ha="center", fontsize=8, va="top")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("")


# Panel a: protein half-life
ax = axes[0]
draw_violin(ax, prot_merged, "log2_protein_hl", "")
stat_u_p, p_u_p = mannwhitneyu(conc, supp, alternative="two-sided")
d_cs_p = cohens_d(conc, supp)
ax.set_title(f"Protein half-life\n(Conc. vs Supp.: p={p_u_p:.1e}, d={d_cs_p:.2f})",
             fontsize=10)


if has_mrna:
    ax2 = axes[1]
    draw_violin(ax2, mrna_merged.dropna(subset=["log2_mrna_hl_all"]),
                "log2_mrna_hl_all", "")
    stat_u_m, p_u_m = mannwhitneyu(conc_m, supp_m, alternative="two-sided")
    d_m = cohens_d(conc_m, supp_m)
    ax2.set_title(f"mRNA half-life (all cell lines)\n"
                  f"(Conc. vs Supp.: p={p_u_m:.1e}, d={d_m:.2f})", fontsize=10)


if has_hem:
    ax3 = axes[2]
    draw_violin(ax3, mrna_merged.dropna(subset=["log2_mrna_hl_hem"]),
                "log2_mrna_hl_hem", "")
    stat_u_h, p_u_h = mannwhitneyu(conc_h, supp_h, alternative="two-sided")
    d_h = cohens_d(conc_h, supp_h)
    ax3.set_title(f"mRNA half-life (hematopoietic only)\n"
                  f"(Conc. vs Supp.: p={p_u_h:.1e}, d={d_h:.2f})", fontsize=10)

plt.suptitle(
    "Half-life integration: multi-layer post-transcriptional control of suppression",
    fontsize=12, y=1.02,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A6_halflife_combined.png", dpi=300, bbox_inches="tight")
plt.close()


# --- Per-cell-line effect size plot ---
if len(per_line_df) > 0:
    fig, ax = plt.subplots(figsize=(10, 5))
    effect_rows = []
    for cl in sorted(mrna_long["cell_line"].unique()):
        sub = mrna_long.loc[mrna_long["cell_line"] == cl]
        sub = sub.rename(columns={"feature_ID": "gene_symbol"})
        joined = atlas_main[["gene_symbol", "gene_class"]].merge(
            sub[["gene_symbol", "log2_mrna_hl"]], on="gene_symbol", how="inner"
        )
        conc_cl = joined.loc[joined["gene_class"] == "consistently_concordant",
        "log2_mrna_hl"]
        supp_cl = joined.loc[joined["gene_class"] == "consistently_suppressed",
        "log2_mrna_hl"]
        if len(conc_cl) > 10 and len(supp_cl) > 10:
            d_cl = cohens_d(conc_cl, supp_cl)
            effect_rows.append({
                "cell_line": cl,
                "cohens_d": d_cl,
                "hematopoietic": cl in HEMATOPOIETIC_LINES,
            })
    eff_df = pd.DataFrame(effect_rows).sort_values("cohens_d")
    colors = ["#8e44ad" if h else "#3498db" for h in eff_df["hematopoietic"]]
    ax.barh(eff_df["cell_line"], eff_df["cohens_d"], color=colors, edgecolor="black")
    ax.axvline(0, color="k", linewidth=0.8)
    ax.set_xlabel("Cohen's d (concordant − suppressed), log₂ mRNA half-life")
    ax.set_title("Per-cell-line effect size: mRNA half-life difference\n"
                 "(purple = hematopoietic, blue = other)", fontsize=11)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_A6_halflife_mrna_by_cellline.png",
                dpi=300, bbox_inches="tight")
    plt.close()

# --- Scatter: protein confidence vs protein half-life
fig, ax = plt.subplots(figsize=(7, 6))
for gc in CLASS_ORDER:
    sub = prot_merged[prot_merged["gene_class"] == gc].dropna(
        subset=["protein_confidence", "log2_protein_hl"]
    )
    ax.scatter(sub["protein_confidence"], sub["log2_protein_hl"],
               c=CLASS_COLORS[gc], label=CLASS_LABELS[gc],
               alpha=0.3, s=15, edgecolors="none")
ax.set_xlabel("Protein confidence (1 − suppression rate)")
ax.set_ylabel("log2 protein half-life (hours)")
ax.set_title(f"Protein confidence vs protein half-life\n"
             f"(Spearman ρ = {rho_pc:.3f}, p = {p_pc:.1e})", fontsize=11)
ax.legend(fontsize=9)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A6_halflife_protein.png", dpi=200, bbox_inches="tight")
plt.close()

# ===================================================================
# PART 4: Three-way decomposition summary
# ===================================================================
section("Three-way decomposition summary")

print("Central dogma decomposition of protein suppression:")
print("=" * 50)

d_prot = cohens_d(conc, supp)
direction_prot = ("SHORTER" if supp.mean() < conc.mean()
                  else "LONGER" if supp.mean() > conc.mean() else "EQUAL")

print(f"\n1. Protein half-life (Mathieson et al. 2018):")
print(f"Suppressed genes have {direction_prot} protein half-lives")
print(f"Concordant median: {2 ** conc.median():.0f}h  vs  "
      f"Suppressed: {2 ** supp.median():.0f}h")
print(f"Effect size: d = {d_prot:.3f}, n_conc={len(conc)}, n_supp={len(supp)}")

if has_mrna:
    d_mrna = cohens_d(conc_m, supp_m)
    direction_mrna = ("SHORTER" if supp_m.mean() < conc_m.mean()
                      else "LONGER" if supp_m.mean() > conc_m.mean() else "EQUAL")

    print(f"\n2. mRNA half-life RNADecayCafe (all cell lines, cross-line median):")
    print(f"Suppressed genes have {direction_mrna} mRNA half-lives")
    print(f"Concordant median: {2 ** conc_m.median():.2f}h  vs  "
          f"Suppressed: {2 ** supp_m.median():.2f}h")
    print(f"Effect size: d = {d_mrna:.3f}")

    if has_hem:
        d_mrna_h = cohens_d(conc_h, supp_h)
        direction_mrna_h = ("SHORTER" if supp_h.mean() < conc_h.mean()
                            else "LONGER" if supp_h.mean() > conc_h.mean()
        else "EQUAL")
        print(f"\nmRNA half-life (hematopoietic only):")
        print(f"Suppressed genes have {direction_mrna_h} mRNA half-lives")
        print(f"Concordant: {2 ** conc_h.median():.2f}h  vs  "
              f"Suppressed: {2 ** supp_h.median():.2f}h  (d = {d_mrna_h:.3f})")