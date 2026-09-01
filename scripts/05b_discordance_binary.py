"""
Addition to 05 analysis

Paired importance analysis: full model vs gene-features-only model.

In the full model rna_rank dominates permutation importance
(~15x any gene feature), making it impossible to interpret what the model
learns from other, sequence and molecular properties. This script re-runs
importance analysis on the gene-features-only model (rna_rank excluded)
"""

import warnings
import sys

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
from src.config import ML_DIR, DATA_DIR, RES_DIR
from src.features import ALL_FEATURES_V4
from src.utils import section, make_tissue_pivot

FIG_DIR = RES_DIR / "figures"
json_path = ML_DIR / 'params.json'

N_FOLDS = 5

N_TOP_FEATURES = 15

# ===================================================================
# Load data
# ===================================================================
section("Load data")

parquet_files = sorted(ML_DIR.glob("df_ml_v4_*.parquet"))
if parquet_files:
    df = pd.read_parquet(parquet_files[-1])
    print(f"Loaded: {parquet_files[-1].name}")
else:
    df = pd.read_csv(DATA_DIR / "master_feature_matrix.csv", low_memory=False)
    print("Loaded: master_feature_matrix.csv (CSV fallback)")

print(f"Shape: {df.shape}")


FEATURES_ALL = [f for f in ALL_FEATURES_V4 if f in df.columns]
FEATURES_WITH_RNA = list(dict.fromkeys(["rna_rank"] + FEATURES_ALL))
FEATURES_GENE_ONLY = [f for f in FEATURES_ALL if f != "rna_rank"]

print(f"Full feature set (with rna_rank):  {len(FEATURES_WITH_RNA)}")
print(f"Gene-features-only (no rna_rank):  {len(FEATURES_GENE_ONLY)}")

with open(json_path, 'r') as f:
    TUNED_PARAMS = json.load(f)

# json turns ints to floats, so cast back
for k in ('max_iter', 'max_depth', 'min_samples_leaf'):
    if k in TUNED_PARAMS:
        TUNED_PARAMS[k] = int(TUNED_PARAMS[k])

TUNED_PARAMS['random_state'] = 42


genes = df["ensembl_id"].values
gkf = GroupKFold(n_splits=N_FOLDS)


# ===================================================================
# STEP 1: 5-fold CV gene-features-only model
# ===================================================================
section("Step 1: Gene-features-only CV (AUC confirmation)")

fold_aucs = []
for fold_i, (train_idx, test_idx) in enumerate(gkf.split(df, groups=genes)):
    X_tr = df.iloc[train_idx][FEATURES_GENE_ONLY]
    X_te = df.iloc[test_idx][FEATURES_GENE_ONLY]
    y_tr = df.iloc[train_idx]["y_bin"]
    y_te = df.iloc[test_idx]["y_bin"]

    clf = HistGradientBoostingClassifier(**TUNED_PARAMS)
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    fold_aucs.append(auc)
    print(f"Fold {fold_i + 1}/5: AUC = {auc:.4f}  "
          f"(n_test={len(test_idx):,}, genes={df.iloc[test_idx]['ensembl_id'].nunique():,})")
print(f"\nGene-only model: AUC = {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}")


# ===================================================================
# STEP 2: Permutation importance gene-features-only
# ===================================================================
section("Step 2: Permutation importance (gene-features-only, fold 0 holdout)")

# Train on folds 1-4, permute on fold 0
fold_assignments = np.full(len(df), -1)
for fold_i, (_, test_idx) in enumerate(gkf.split(df, groups=genes)):
    fold_assignments[test_idx] = fold_i

fold0_mask = fold_assignments == 0

X_tr_perm = df[~fold0_mask][FEATURES_GENE_ONLY]
y_tr_perm = df[~fold0_mask]["y_bin"]
X_te_perm = df[fold0_mask][FEATURES_GENE_ONLY]
y_te_perm = df[fold0_mask]["y_bin"]

clf_perm = HistGradientBoostingClassifier(**TUNED_PARAMS)
clf_perm.fit(X_tr_perm, y_tr_perm)

print(f"Held-out fold 0: n={fold0_mask.sum():,}, "
      f"AUC={roc_auc_score(y_te_perm, clf_perm.predict_proba(X_te_perm)[:, 1]):.4f}")
print("Running permutation importance (n_repeats=10)...")

perm_result = permutation_importance(
    clf_perm, X_te_perm, y_te_perm,
    n_repeats=10, random_state=42, n_jobs=-1, scoring="roc_auc",
)

perm_gene_df = pd.DataFrame({
    "feature": FEATURES_GENE_ONLY,
    "importance_mean": perm_result.importances_mean,
    "importance_std": perm_result.importances_std,
}).sort_values("importance_mean", ascending=False)

print("\nTop 20 features (gene-only model):")
print(perm_gene_df.head(20).to_string(index=False))

perm_gene_df.to_csv(ML_DIR / "perm_importance_gene_only.csv", index=False)
print(f"\nSaved: perm_importance_gene_only.csv")


# ===================================================================
# STEP 3: Tissue-stratified importance gene features only
# ===================================================================
section("Step 3: Tissue-stratified importance (gene-features-only)")

tissue_imp_rows = []
tissues = df["ts_tissue"].unique()

for tissue in sorted(tissues):
    grp = df[df["ts_tissue"] == tissue]
    if len(grp) < 2000:
        print(f"[skip] {tissue}: n={len(grp):,} < 2000")
        continue

    tissue_genes = grp["ensembl_id"].values
    gss = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42)
    tr_t, te_t = next(gss.split(grp, groups=tissue_genes))

    clf_t = HistGradientBoostingClassifier(**TUNED_PARAMS)
    clf_t.fit(grp.iloc[tr_t][FEATURES_GENE_ONLY], grp.iloc[tr_t]["y_bin"])

    perm_t = permutation_importance(
        clf_t, grp.iloc[te_t][FEATURES_GENE_ONLY], grp.iloc[te_t]["y_bin"],
        n_repeats=5, random_state=42, n_jobs=-1, scoring="roc_auc",
    )

    for i, feat in enumerate(FEATURES_GENE_ONLY):
        tissue_imp_rows.append({
            "tissue": tissue,
            "feature": feat,
            "importance": perm_t.importances_mean[i],
        })

    top3 = sorted(zip(FEATURES_GENE_ONLY, perm_t.importances_mean),
                  key=lambda x: -x[1])[:3]
    print(f"{tissue:20s}  n={len(grp):,}  "
          f"top3: {', '.join(f'{f}={v:.4f}' for f,v in top3)}")

tissue_gene_imp_df = pd.DataFrame(tissue_imp_rows)
tissue_gene_imp_df.to_csv(
    ML_DIR / "tissue_feature_importance_gene_only.csv", index=False
)

# ===================================================================
# STEP 4: figures
# ===================================================================
section("Step 4: figures")

# --- Load full-model results from 05_discordance_binary.py outputs ---
perm_full_path = ML_DIR / "perm_importance_detection.csv"
tissue_full_path = ML_DIR / "tissue_feature_importance.csv"

if not perm_full_path.exists():
    print(f"WARNING: {perm_full_path} not found")
    sys.exit(1)
if not tissue_full_path.exists():
    print(f"WARNING: {tissue_full_path} not found")
    sys.exit(1)

perm_full_df = pd.read_csv(perm_full_path)
tissue_full_imp_df = pd.read_csv(tissue_full_path)

# -----------------------------------------------------------------------
# Figure A: Paired permutation importance bar charts
# -----------------------------------------------------------------------
TOP_N = 15

# Full model: top N (will include rna_rank at top)
top_full = perm_full_df.head(TOP_N).sort_values("importance_mean")

# Gene-only model: top N (rna_rank excluded by construction)
top_gene = perm_gene_df.head(TOP_N).sort_values("importance_mean")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Left: full model Δ ±
ax1.barh(
    top_full["feature"], top_full["importance_mean"],
    xerr=top_full["importance_std"],
    color="steelblue", ecolor="gray", capsize=2,
)
ax1.set_xlabel("Permutation importance (ΔAUC, mean ± std)")
ax1.set_title(f"Full model (RNA + all features)\nTop {TOP_N} features")
ax1.tick_params(axis="y", labelsize=9)

# Right: gene-only model
ax2.barh(
    top_gene["feature"], top_gene["importance_mean"],
    xerr=top_gene["importance_std"],
    color="darkorange", ecolor="gray", capsize=2,
)
ax2.set_xlabel("Permutation importance (ΔAUC, mean ± std)")
ax2.set_title(f"Gene-features-only model (no RNA)\nTop {TOP_N} features")
ax2.tick_params(axis="y", labelsize=9)

xmax = max(top_full["importance_mean"].max(), top_gene["importance_mean"].max()) * 1.15
ax1.set_xlim(0, xmax)
ax2.set_xlim(0, xmax)

plt.suptitle(
    "Permutation importance: RNA dominates the full model;\n"
    "gene-only model reveals intrinsic determinants of protein detectability",
    fontsize=11, y=1.01,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_perm_importance_paired.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: fig_perm_importance_paired.png")

# -----------------------------------------------------------------------
# Figure B: Paired tissue heatmaps
# -----------------------------------------------------------------------
pivot_full = make_tissue_pivot(tissue_full_imp_df, exclude_rna=False)
pivot_gene = make_tissue_pivot(tissue_gene_imp_df, exclude_rna=True)


fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(20, 8),
    gridspec_kw={"wspace": 0.35}
)

sns.heatmap(
    pivot_full, cmap="YlOrRd", ax=ax1, linewidths=0.3,
    cbar_kws={"label": "Permutation importance"},
)
ax1.set_title(f"Full model: top {N_TOP_FEATURES} features\n(rna_rank dominates)", fontsize=11)
ax1.set_xlabel("")
ax1.set_ylabel("")
ax1.tick_params(axis="x", rotation=45, labelsize=8)
ax1.tick_params(axis="y", labelsize=9)

sns.heatmap(
    pivot_gene, cmap="YlOrRd", ax=ax2, linewidths=0.3,
    cbar_kws={"label": "Permutation importance"},
)
ax2.set_title(f"Gene-features-only model top {N_TOP_FEATURES} features\n(rna_rank excluded)", fontsize=11)
ax2.set_xlabel("")
ax2.set_ylabel("")
ax2.tick_params(axis="x", rotation=45, labelsize=8)
ax2.tick_params(axis="y", labelsize=9)

plt.suptitle(
    "Tissue-stratified feature importance:\n"
    "intrinsic gene properties as drivers of RNA-protein discordance",
    fontsize=12, y=1.02,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_tissue_heatmap_paired.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: fig_tissue_heatmap_paired.png")


# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")

print(f"Gene-features-only model: AUC = {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}")
print("Top 10 features gene-only model:")
print(perm_gene_df.head(10)[["feature", "importance_mean", "importance_std"]].to_string(index=False))

