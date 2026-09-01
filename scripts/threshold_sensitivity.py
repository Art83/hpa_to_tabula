"""
Sensitivity analysis: threshold robustness for discordance categories.

Sweeps two threshold:
  1. RNA-rank cutoffs that define "high RNA" / "low RNA" observations
  2. Suppression-rate cutoffs that classify genes as suppressed / concordant
"""

import warnings

warnings.filterwarnings("ignore")

import pandas as pd
from itertools import product
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import ML_DIR, EXT_DIR, RES_DIR
from src.utils import section,classify_genes,jaccard,classifiable_universe,enrichment_or

FIG_DIR = RES_DIR / "figures"
OUT_DIR = RES_DIR / "tables"

CLASS_SUPP = "consistently_suppressed"
CLASS_CONC = "consistently_concordant"
CLASSIFIABLE = ["consistently_concordant", "variable", "consistently_suppressed"]


DEFAULT_RNA_HIGH = 0.70
DEFAULT_SUPP = 0.80
DEFAULT_CONC = 0.20
# ==================================================================
# Load data
# ==================================================================
section("Load data")

scores = pd.read_csv(ML_DIR / "discordance_scores.csv")
print(f"Observations: {scores.shape[0]:,}")

# Gene profiles (for OOF predictions)
profiles = pd.read_csv(ML_DIR / "gene_discordance_profiles.csv")
print(f"Gene profiles: {len(profiles):,}")

drug_targets = {}
for name, fname in [("dgidb", "dgidb_matched_targets.csv"),
                    ("chembl", "chembl_matched_targets.csv")]:
    fpath = OUT_DIR / fname
    if not fpath.exists():
        fpath = EXT_DIR / fname
    if fpath.exists():
        dt = pd.read_csv(fpath)
        col = [c for c in dt.columns if "ensg" in c.lower() or "ensembl" in c.lower()]
        if col:
            drug_targets[name] = set(dt[col[0]].dropna().unique())
            print(f"{name}: {len(drug_targets[name]):,} targets")
        else:
            print(f"{name}: loaded but no ENSG column found")
    else:
        print(f"{name}: file not found at {fpath}")

if not drug_targets:
    FileNotFoundError("Files were enrichment wre not found")


# ==================================================================
# the published gene classes
# ==================================================================
default_suppressed = set(profiles.loc[
                             profiles["gene_class"] == CLASS_SUPP, "ensembl_id"])
default_concordant = set(profiles.loc[
                             profiles["gene_class"] == CLASS_CONC, "ensembl_id"])

# Sanity check: classify_genes at defaults should reproduce the published classes
_chk = classify_genes(scores, DEFAULT_RNA_HIGH, DEFAULT_SUPP, DEFAULT_CONC)
_chk_s = set(_chk.loc[_chk["gene_class"] == CLASS_SUPP, "ensembl_id"])
_chk_c = set(_chk.loc[_chk["gene_class"] == CLASS_CONC, "ensembl_id"])
print(f"classify_genes vs published Jaccard suppressed="
      f"{jaccard(_chk_s, default_suppressed):.3f}, "
      f"concordant={jaccard(_chk_c, default_concordant):.3f}")

# Sweep ranges
RNA_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
SUPP_THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
CONC_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]

# ==================================================================
# RNA rank threshold sweep
# ==================================================================
section("Part 1: RNA rank threshold sweep")

rna_sweep_rows = []
for rna_high in RNA_THRESHOLDS:
    gc = classify_genes(scores, rna_high, DEFAULT_SUPP, DEFAULT_CONC)
    bg = classifiable_universe(gc)

    supp_set = set(gc.loc[gc["gene_class"] == CLASS_SUPP, "ensembl_id"])
    conc_set = set(gc.loc[gc["gene_class"] == CLASS_CONC, "ensembl_id"])

    row = {
        "rna_high": rna_high,
        "n_suppressed": len(supp_set),
        "n_concordant": len(conc_set),
        "n_variable": int((gc["gene_class"] == "variable").sum()),
        "jaccard_suppressed": jaccard(supp_set, default_suppressed),
        "jaccard_concordant": jaccard(conc_set, default_concordant),
    }

    for source, targets in drug_targets.items():
        or_s, p_s, hits_s, _ = enrichment_or(gc, CLASS_SUPP, targets, bg)
        or_c, p_c, _, _ = enrichment_or(gc, CLASS_CONC, targets, bg)
        row[f"{source}_supp_OR"] = or_s
        row[f"{source}_supp_p"] = p_s
        row[f"{source}_supp_hits"] = hits_s
        row[f"{source}_conc_OR"] = or_c
        row[f"{source}_conc_p"] = p_c

    rna_sweep_rows.append(row)
    print(f"  RNA>{rna_high:.2f}: supp={row['n_suppressed']:,}  "
          f"conc={row['n_concordant']:,}  "
          f"J_supp={row['jaccard_suppressed']:.3f}  "
          f"J_conc={row['jaccard_concordant']:.3f}")

rna_sweep_df = pd.DataFrame(rna_sweep_rows)
rna_sweep_df.to_csv(OUT_DIR / "sensitivity_rna_threshold.csv", index=False)

# ==================================================================
# Suppression rate threshold sweep
# ==================================================================
section("Part 2: Suppression rate threshold sweep")

supp_sweep_rows = []
for supp_thresh, conc_thresh in product(SUPP_THRESHOLDS, CONC_THRESHOLDS):
    if conc_thresh >= supp_thresh:
        continue
    gc = classify_genes(scores, DEFAULT_RNA_HIGH, supp_thresh, conc_thresh)
    bg = classifiable_universe(gc)

    supp_set = set(gc.loc[gc["gene_class"] == CLASS_SUPP, "ensembl_id"])
    conc_set = set(gc.loc[gc["gene_class"] == CLASS_CONC, "ensembl_id"])

    row = {
        "supp_thresh": supp_thresh,
        "conc_thresh": conc_thresh,
        "n_suppressed": len(supp_set),
        "n_concordant": len(conc_set),
        "jaccard_suppressed": jaccard(supp_set, default_suppressed),
        "jaccard_concordant": jaccard(conc_set, default_concordant),
    }

    for source, targets in drug_targets.items():
        or_s, p_s, _, _ = enrichment_or(gc, CLASS_SUPP, targets, bg)
        or_c, p_c, _, _ = enrichment_or(gc, CLASS_CONC, targets, bg)
        row[f"{source}_supp_OR"] = or_s
        row[f"{source}_supp_p"] = p_s
        row[f"{source}_conc_OR"] = or_c
        row[f"{source}_conc_p"] = p_c

    supp_sweep_rows.append(row)

supp_sweep_df = pd.DataFrame(supp_sweep_rows)
supp_sweep_df.to_csv(OUT_DIR / "sensitivity_supprate_threshold.csv", index=False)

print(f"Combinations evaluated: {len(supp_sweep_df)}")
print(f"Suppression rate range: {SUPP_THRESHOLDS[0]}-{SUPP_THRESHOLDS[-1]}")
print(f"Concordance rate range: {CONC_THRESHOLDS[0]}-{CONC_THRESHOLDS[-1]}")

# ==================================================================
# Top-gene stability
# ==================================================================
section("Part 3: Top-gene stability")

# Top-50 by suppression rate among the PUBLISHED suppressed class
_pub_supp = profiles[profiles["gene_class"] == CLASS_SUPP].copy()
if "suppression_rate" in _pub_supp.columns:
    default_top50 = set(_pub_supp.nlargest(50, "suppression_rate")["ensembl_id"])
else:
    default_top50 = set(_pub_supp["ensembl_id"])
    print("(no suppression_rate column in profiles; using full published set)")

stability_rows = []
for rna_high in RNA_THRESHOLDS:
    gc = classify_genes(scores, rna_high, DEFAULT_SUPP, DEFAULT_CONC)
    supp_genes = gc[gc["gene_class"] == CLASS_SUPP]
    if len(supp_genes) == 0:
        continue

    top50 = set(supp_genes.nlargest(min(50, len(supp_genes)),
                                    "suppression_rate")["ensembl_id"])
    overlap = len(top50 & default_top50) / max(len(top50), 1)

    stability_rows.append({
        "rna_high": rna_high,
        "top50_overlap_with_default": overlap,
        "n_suppressed_total": len(supp_genes),
    })
    print(f"RNA>{rna_high:.2f}: top-50 overlap = {overlap:.1%}  "
          f"(of {len(supp_genes)} suppressed)")

stability_df = pd.DataFrame(stability_rows)
stability_df.to_csv(OUT_DIR / "sensitivity_top_gene_stability.csv", index=False)

# ==================================================================
# Figures
# ==================================================================
section("Figures")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# 1a: Class sizes
ax = axes[0, 0]
ax.plot(rna_sweep_df["rna_high"], rna_sweep_df["n_suppressed"], "o-", color="red", label="Suppressed")
ax.plot(rna_sweep_df["rna_high"], rna_sweep_df["n_concordant"], "o-", color="green", label="Concordant")
ax.plot(rna_sweep_df["rna_high"], rna_sweep_df["n_variable"], "o-", color="gray", label="Variable")
ax.axvline(DEFAULT_RNA_HIGH, color="black", linestyle="--", alpha=0.5, label="Default")
ax.set_xlabel("RNA rank threshold (high)")
ax.set_ylabel("Number of genes")
ax.set_title("Gene class sizes vs RNA threshold")
ax.legend(fontsize=8)

# 1b: Jaccard overlap with default
ax = axes[0, 1]
ax.plot(rna_sweep_df["rna_high"], rna_sweep_df["jaccard_suppressed"], "o-", color="red", label="Suppressed")
ax.plot(rna_sweep_df["rna_high"], rna_sweep_df["jaccard_concordant"], "o-", color="green", label="Concordant")
ax.axvline(DEFAULT_RNA_HIGH, color="black", linestyle="--", alpha=0.5)
ax.set_xlabel("RNA rank threshold (high)")
ax.set_ylabel("Jaccard similarity with published classes")
ax.set_title("Gene list stability vs RNA threshold")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8)

# 1c: Drug target enrichment OR (suppressed class)
ax = axes[0, 2]
for source in drug_targets:
    col = f"{source}_supp_OR"
    sig_col = f"{source}_supp_p"
    ax.plot(rna_sweep_df["rna_high"], rna_sweep_df[col], "o-", label=source)
    sig_mask = rna_sweep_df[sig_col] < 0.05
    ax.scatter(rna_sweep_df.loc[sig_mask, "rna_high"], rna_sweep_df.loc[sig_mask, col],
               s=80, facecolors="none", edgecolors="black", linewidths=1.5, zorder=5)
ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
ax.axvline(DEFAULT_RNA_HIGH, color="black", linestyle="--", alpha=0.5)
ax.set_xlabel("RNA rank threshold (high)")
ax.set_ylabel("Odds ratio")
ax.set_title("Drug target enrichment (suppressed)\n(open circle = p < 0.05)")
ax.legend(fontsize=8)

# 2a: dgidb enrichment OR heatmap
if "dgidb" in drug_targets:
    ax = axes[1, 0]
    pivot = supp_sweep_df.pivot_table(index="supp_thresh", columns="conc_thresh", values="dgidb_supp_OR")
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "OR"})
    ax.set_title("DGIdb enrichment OR (suppressed)")
    ax.set_xlabel("Concordance threshold (<)")
    ax.set_ylabel("Suppression threshold (>)")
else:
    axes[1, 0].text(0.5, 0.5, "No DGIdb data", ha="center", va="center", transform=axes[1, 0].transAxes)

# 2b: Jaccard suppressed heatmap
ax = axes[1, 1]
pivot_j = supp_sweep_df.pivot_table(index="supp_thresh", columns="conc_thresh", values="jaccard_suppressed")
sns.heatmap(pivot_j, annot=True, fmt=".2f", cmap="YlGn", ax=ax, cbar_kws={"label": "Jaccard"})
ax.set_title("Suppressed gene list stability (Jaccard)")
ax.set_xlabel("Concordance threshold (<)")
ax.set_ylabel("Suppression threshold (>)")

# 2c: Number of suppressed genes heatmap
ax = axes[1, 2]
pivot_n = supp_sweep_df.pivot_table(index="supp_thresh", columns="conc_thresh", values="n_suppressed")
sns.heatmap(pivot_n, annot=True, fmt=".0f", cmap="Blues", ax=ax, cbar_kws={"label": "Count"})
ax.set_title("Number of suppressed genes")
ax.set_xlabel("Concordance threshold (<)")
ax.set_ylabel("Suppression threshold (>)")

plt.suptitle("Threshold sensitivity analysis", fontsize=14, y=1.01)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_threshold_sensitivity.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {FIG_DIR / 'fig_threshold_sensitivity.png'}")

# ==================================================================
# Summary
# ==================================================================
section("Summary")

print("RNA rank sweep:")
if drug_targets:
    source = list(drug_targets.keys())[0]
    ors = rna_sweep_df[f"{source}_supp_OR"]
    consistent = "YES" if (ors > 1).all() or (ors < 1).all() else "NO"
    print(f"Enrichment OR direction consistent across all thresholds: {consistent}")
    print(f"OR range ({source} suppressed): {ors.min():.2f}-{ors.max():.2f}")

print(f"\nSuppression rate sweep:")
print(f"Jaccard with published (suppressed): "
      f"min={supp_sweep_df['jaccard_suppressed'].min():.3f}  "
      f"max={supp_sweep_df['jaccard_suppressed'].max():.3f}")
print(f"Gene count range: {supp_sweep_df['n_suppressed'].min()}-{supp_sweep_df['n_suppressed'].max()}")

print(f"\nTop-gene stability:")
for _, r in stability_df.iterrows():
    print(f"RNA>{r['rna_high']:.2f}: {r['top50_overlap_with_default']:.0%} of top-50 retained")
