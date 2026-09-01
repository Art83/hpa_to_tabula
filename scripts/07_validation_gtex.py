"""
External validation against GTEx proteogenomics (Jiang et al. 2020, Cell).

Two orthogonal checks against mmc3.xlsx (comes from Sups - open access) sheet "E protein tissue median":
  Detection-rate concordance (primary): protein_confidence vs fraction of
      GTEx tissues where the protein exceeded MS detection.
  Abundance concordance (secondary): protein_confidence vs median log2
      relative abundance across detected GTEx tissues.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import EXT_DIR, ML_DIR, RES_DIR
from src.utils import (section,
                       cliffs_delta_from_u,
                       spearman_bootstrap)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths + knobs
# ---------------------------------------------------------------------------
GTEX_XLSX = EXT_DIR / "mmc3.xlsx"
GTEX_SHEET = "E protein tissue median"
ATLAS_CSV = ML_DIR / "gene_discordance_profiles.csv"

OUT_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"

MIN_DETECTED = 3      # at least this many tissues for a stable median
N_BOOTSTRAP = 1000
N_PERMUTATIONS = 1000
SEED = 42


# ---------------------------------------------------------------------------
# 1. Load + reshape GTEx
# ---------------------------------------------------------------------------
section("Load GTEx protein medians")

prot = pd.read_excel(GTEX_XLSX, sheet_name=GTEX_SHEET)
prot = prot.rename(columns={prot.columns[0]: "ensembl_id"})
prot["ensembl_id"] = prot["ensembl_id"].astype(str).str.split(".").str[0]


prot['Heart'] = prot[['Heart Atrial', 'Heart Ventricle']].median(axis=1)
tissue_cols = ['Heart', 'Stomach', 'Pancreas', 'Prostate', 'Breast', 'Brain Cerebellum', 'Uterus', 'Brain Cortex','Muscle Skeletal','Skin Unexpo','Spleen','Small Intestine',
                      'Liver', 'Lung', 'Testis']
for c in tissue_cols:
    prot[c] = pd.to_numeric(prot[c], errors="coerce")

n_assayed = len(tissue_cols)
print(f"GTEx: {len(prot):,} genes x {n_assayed} tissues")

parquet_files = sorted(ML_DIR.glob("df_ml_v4_*.parquet"))
if parquet_files:
    df = pd.read_parquet(parquet_files[-1])
    print(f"Loaded: {parquet_files[-1].name}")
else:
    df = pd.read_csv(PROJECT_ROOT / "master_feature_matrix.csv", low_memory=False)
    print("Loaded: master_feature_matrix.csv")


# ---------------------------------------------------------------------------
# 2. Per-gene summaries
# ---------------------------------------------------------------------------
section("Per-gene MS summaries")


ms = prot.set_index("ensembl_id")[tissue_cols]
gene_ms = pd.DataFrame({
    "ms_median":   ms.median(axis=1, skipna=True),
    "n_detected":  ms.notna().sum(axis=1),
    "n_assayed":   n_assayed,
}).reset_index()
gene_ms["ms_detection_rate"] = gene_ms["n_detected"] / gene_ms["n_assayed"]

print(f"Genes with >=1 detection:            {(gene_ms['n_detected'] > 0).sum():,}")
print(f"Genes with >={MIN_DETECTED} detections (stable median): "
      f"{(gene_ms['n_detected'] >= MIN_DETECTED).sum():,}")

# ---------------------------------------------------------------------------
# 3. Merge with atlas
# ---------------------------------------------------------------------------
section("Merge with atlas")

atlas = pd.read_csv(ATLAS_CSV)[["ensembl_id", "gene_class", "protein_confidence"]]
atlas["ensembl_id"] = atlas["ensembl_id"].astype(str).str.split(".").str[0]

# GEt rid of low expression, they only add noise here.
atlas = atlas[~atlas['gene_class'].str.contains("low_expression")]
print(f"Atlas: {len(atlas):,} genes")

merged = gene_ms.merge(atlas, on="ensembl_id", how="inner")
print(f"Merged (atlas and GTEx): {len(merged):,} genes")
merged.to_csv(OUT_DIR / "A8b_gtex_validation.csv", index=False)


df_for_merging = atlas[['ensembl_id', 'gene_class']]
for_secreted = df.merge(df_for_merging, on="ensembl_id", how="inner")
for_secreted = for_secreted[['ensembl_id', "is_secreted"]]
# ---------------------------------------------------------------------------
# 4. Correlation analyses
# ---------------------------------------------------------------------------
# Detection rate is near-ceiling (GTEx release is pre-filtered to quantifiable
# genes), so it has almost no variance to correlate against. Abundance and
# tissue-variance are the informative endpoints here.
section("Spearman correlations")

rho_a, lo_a, hi_a, p_a, n_a = spearman_bootstrap(
    merged["protein_confidence"], merged["ms_median"], n_boot=N_BOOTSTRAP, n_perm=N_PERMUTATIONS, seed=SEED)
print(f"protein_confidence vs GTEx median log2 abundance [PRIMARY]:")
print(f"rho = {rho_a:.3f}  95% CI [{lo_a:.3f}, {hi_a:.3f}]  "
      f"p(perm) = {p_a:.4f}  n = {n_a:,}")

ms_full = prot.set_index("ensembl_id")[tissue_cols]
ms_sd = ms_full.std(axis=1, skipna=True).rename("ms_sd").reset_index()
ms_sd["ensembl_id"] = ms_sd["ensembl_id"].astype(str).str.split(".").str[0]
merged = merged.merge(ms_sd, on="ensembl_id", how="left")

# Use (1 - protein_confidence) so positive rho = more discordant -> more variable
rho_v, lo_v, hi_v, p_v, n_v = spearman_bootstrap(
    1 - merged["protein_confidence"], merged["ms_sd"], n_boot=N_BOOTSTRAP, n_perm=N_PERMUTATIONS, seed=SEED)
print(f"\n (1 − protein_confidence) vs GTEx tissue SD [SECONDARY]:")
print(f"rho = {rho_v:.3f}  95% CI [{lo_v:.3f}, {hi_v:.3f}]  "
      f"p(perm) = {p_v:.4f}  n = {n_v:,}")

rho_d, lo_d, hi_d, p_d, n_d = spearman_bootstrap(
    merged["protein_confidence"], merged["ms_detection_rate"], n_boot=N_BOOTSTRAP, n_perm=N_PERMUTATIONS, seed=SEED)
print(f"\nprotein_confidence vs GTEx detection rate [TERTIARY, ceiling]:")
print(f"rho = {rho_d:.3f}  95% CI [{lo_d:.3f}, {hi_d:.3f}]  "
      f"p(perm) = {p_d:.4f}  n = {n_d:,}")

# ---------------------------------------------------------------------------
# 5. Class-stratified tests
# ---------------------------------------------------------------------------
section("Class-stratified comparisons (primary = abundance)")

sub = merged[merged["n_detected"] >= MIN_DETECTED]
classes = sorted(sub["gene_class"].dropna().unique())
groups = [sub.loc[sub["gene_class"] == c, "ms_median"].dropna().values
          for c in classes]
kw = stats.kruskal(*groups)
print(f"Kruskal-Wallis on ms_median: H = {kw.statistic:.2f}, p = {kw.pvalue:.2e}")

rows = []
for i in range(len(classes)):
    for j in range(i + 1, len(classes)):
        a, b = groups[i], groups[j]
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({
            "class_A": classes[i], "class_B": classes[j],
            "n_A": len(a), "n_B": len(b),
            "median_A": float(np.median(a)), "median_B": float(np.median(b)),
            "U": float(u.statistic), "p_raw": float(u.pvalue),
            "cliffs_delta": cliffs_delta_from_u(u.statistic, len(a), len(b)),
        })
pair_df = pd.DataFrame(rows)
pair_df["p_bh"] = multipletests(pair_df["p_raw"], method="fdr_bh")[1]
pair_df = pair_df.sort_values("p_bh").reset_index(drop=True)

print("\nPairwise Mann-Whitney + Cliff's delta on ms_median (BH-corrected):")
with pd.option_context("display.float_format", lambda x: f"{x:.4g}"):
    print(pair_df.to_string(index=False))
pair_df.to_csv(OUT_DIR / "A8b_gtex_pairwise.csv", index=False)

section("Class-stratified TISSUE VARIABILITY (ms_sd) - monotone gradient")

sd_sub = sub.dropna(subset=["ms_sd", "gene_class"])
order = ["consistently_concordant", "variable", "consistently_suppressed"]
order = [c for c in order if c in sd_sub["gene_class"].unique()]

print("Per-class GTEx cross-tissue SD:")
for c in order:
    v = sd_sub.loc[sd_sub["gene_class"] == c, "ms_sd"].values
    print(f"  {c:28s} n={len(v):5d}  mean={v.mean():.3f}  median={np.median(v):.3f}")

kw_sd = stats.kruskal(*[sd_sub.loc[sd_sub["gene_class"] == c, "ms_sd"].values
                        for c in order])
print(f"\nKruskal-Wallis on ms_sd: H = {kw_sd.statistic:.2f}, p = {kw_sd.pvalue:.2e}")

# The two comparisons that define the inverted-U: variable should exceed BOTH extremes
print("\nPairwise (Mann-Whitney + Cliff's delta on ms_sd):")
pairs = [("variable", "consistently_concordant"),
         ("variable", "consistently_suppressed"),
         ("consistently_concordant", "consistently_suppressed")]
for a_name, b_name in pairs:
    if a_name not in order or b_name not in order:
        continue
    a = sd_sub.loc[sd_sub["gene_class"] == a_name, "ms_sd"].values
    b = sd_sub.loc[sd_sub["gene_class"] == b_name, "ms_sd"].values
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    d = cliffs_delta_from_u(u.statistic, len(a), len(b))
    print(f"  {a_name:24s} vs {b_name:24s}  "
          f"med {np.median(a):+.3f} vs {np.median(b):+.3f}  "
          f"delta={d:+.3f}  p={u.pvalue:.2e}")

section("Secretion: is suppressed-class low abundance just secretion?")


m2 = sub.merge(for_secreted, on="ensembl_id", how="inner")
def _med(df, cls, sec_flag):
    v = df.loc[(df["gene_class"] == cls) & (df["is_secreted"] == sec_flag),
               "ms_median"].dropna().values
    return v

conc_ref = m2.loc[m2["gene_class"] == "consistently_concordant", "ms_median"].dropna()
sec_supp = _med(m2, "consistently_suppressed", 1)
non_supp = _med(m2, "consistently_suppressed", 0)

print(f"Concordant reference        n={len(conc_ref):5d}  median ms={np.median(conc_ref):+.3f}")
print(f"Suppressed & secreted       n={len(sec_supp):5d}  median ms={np.median(sec_supp):+.3f}")
print(f"Suppressed & NOT secreted   n={len(non_supp):5d}  median ms={np.median(non_supp):+.3f}")

if len(sec_supp) > 5 and len(non_supp) > 5:
    u = stats.mannwhitneyu(sec_supp, non_supp, alternative="two-sided")
    d = cliffs_delta_from_u(u.statistic, len(sec_supp), len(non_supp))
    print(f"\nSecreted vs non-secreted WITHIN suppressed: "
          f"delta={d:+.3f}  p={u.pvalue:.2e}")

# Collapse to gene level: one median MS abundance per gene
g = (m2.groupby("ensembl_id")
       .agg(gene_class=("gene_class", "first"),
            is_secreted=("is_secreted", "first"),
            ms_median=("ms_median", "median"))
       .dropna(subset=["ms_median"]))

conc = g.loc[g["gene_class"] == "consistently_concordant", "ms_median"].values
sec  = g.loc[(g["gene_class"] == "consistently_suppressed") & (g["is_secreted"] == 1), "ms_median"].values
nsec = g.loc[(g["gene_class"] == "consistently_suppressed") & (g["is_secreted"] == 0), "ms_median"].values

print(f"Concordant            n={len(conc):5d}  median={np.median(conc):+.3f}")
print(f"Suppressed secreted   n={len(sec):5d}  median={np.median(sec):+.3f}")
print(f"Suppressed non-sec    n={len(nsec):5d}  median={np.median(nsec):+.3f}")

u = stats.mannwhitneyu(sec, nsec, alternative="two-sided")
d = cliffs_delta_from_u(u.statistic, len(sec), len(nsec))
print(f"\nSecreted vs non-secreted within suppressed (gene-level): "
      f"delta={d:+.3f}  p={u.pvalue:.2e}  (n_sec={len(sec)}, n_nonsec={len(nsec)})")
# ---------------------------------------------------------------------------
# 6. Figure
# ---------------------------------------------------------------------------
section("Figure")

# Subset used for abundance-based panel (needs a stable per-gene median)
sub = merged[merged["n_detected"] >= MIN_DETECTED]

class_order = [c for c in
               ["consistently_concordant", "variable",
                "consistently_suppressed", "low_expression"]
               if c in classes]
for c in classes:
    if c not in class_order:
        class_order.append(c)

palette_full = {
    "consistently_concordant": "#27ae60",
    "variable":                "#95a5a6",
    "consistently_suppressed": "#e74c3c",
    "low_expression":          "#f39c12",
}
palette = {c: palette_full.get(c, "#7f8c8d") for c in class_order}

fig, axes = plt.subplots(1, 3, figsize=(16, 5),
                         gridspec_kw={"width_ratios": [1.2, 1.2, 1.0]})

# Panel 1: abundance by class (primary)
# ≥
sns.boxplot(data=sub, x="gene_class", y="ms_median",
            order=class_order, palette=palette, ax=axes[0], fliersize=1)
axes[0].set_title(f"GTEx log2 abundance by IHC class\n(primary; n_det ≥ {MIN_DETECTED})")
axes[0].set_ylabel("Median log2 relative protein abundance")
axes[0].set_xlabel("")
axes[0].set_xticklabels(
    [c.replace("consistently_", "") for c in class_order],
    rotation=15, ha="right"
)
axes[0].axhline(0, ls="--", lw=0.8, color="#7f8c8d")

# Panel 2: tissue SD by class (secondary)
sns.boxplot(data=merged, x="gene_class", y="ms_sd",
            order=class_order, palette=palette, ax=axes[1], fliersize=1)
axes[1].set_title("GTEx tissue SD by IHC class\n(secondary; cross-tissue variability)")
axes[1].set_ylabel("SD of log2 abundance across GTEx tissues")
axes[1].set_xlabel("")
axes[1].set_xticklabels(
    [c.replace("consistently_", "") for c in class_order],
    rotation=15, ha="right"
)

# Panel 3: scatter (1 − protein_confidence) vs ms_sd
# ±
x = 1 - merged["protein_confidence"]
y = merged["ms_sd"]
axes[2].scatter(x, y, s=2, alpha=0.15, color="#34495e", rasterized=True)
bins = np.linspace(0, 1, 11)
binned = merged.assign(_disc=x).groupby(
    pd.cut(x, bins), observed=True
)["ms_sd"].agg(["mean", "std", "count"])
centers = 0.5 * (bins[:-1] + bins[1:])
sem = (binned["std"] / np.sqrt(binned["count"])).values
axes[2].errorbar(centers, binned["mean"].values, yerr=sem,
                 color="#c0392b", lw=2, marker="o", capsize=3,
                 label="binned mean ± SEM")
axes[2].set_xlabel("IHC discordance (1 − protein_confidence)")
axes[2].set_ylabel("GTEx tissue SD (log2)")
axes[2].set_title(f"rho = {rho_v:.2f}  [{lo_v:.2f}, {hi_v:.2f}]  n = {n_v:,}")
axes[2].legend(loc="upper left", fontsize=9)

plt.tight_layout()
fig_path = FIG_DIR / "fig_gtex_validation.png"
fig.savefig(fig_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {fig_path}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
section("SUMMARY")
print(f"n(atlas and GTEx)  = {len(merged):,}")
print(f"Primary: rho(protein_confidence, log2 abundance) "
      f"= {rho_a:.3f} [{lo_a:.3f}, {hi_a:.3f}]  p_perm = {p_a:.4f}")
print(f"Secondary: rho(1 − protein_confidence, tissue SD) "
      f"= {rho_v:.3f} [{lo_v:.3f}, {hi_v:.3f}]  p_perm = {p_v:.4f}")
print(f"Tertiary: rho(protein_confidence, detection rate) "
      f"= {rho_d:.3f} [{lo_d:.3f}, {hi_d:.3f}]  "
      f"p_perm = {p_d:.4f}  (ceiling-limited)")
print(f"Kruskal-Wallis on ms_median: H = {kw.statistic:.2f}, "
      f"p = {kw.pvalue:.2e}")