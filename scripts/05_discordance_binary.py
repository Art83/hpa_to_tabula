"""
Analysis 1: Protein detection & discordance (Paper's spine).
  - 5-fold GroupKFold (gene-grouped) with per-fold metrics -> mean & std
  - Out-of-fold predictions for unbiased residual / discordance scores
  - Calibration assessment (reliability diagram + Brier score + ECE)
  - Both ablative and additive importance
  - LOTO with brain-as-one-unit sensitivity analysis
  - Multiple metrics: ROC-AUC, PR-AUC, Brier, log-loss, MCC, balanced accuracy + Bootstrap 95% CIs for AUC numbers
"""

import warnings

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss
)
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from scipy.stats import loguniform, randint
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json


warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

from src.config import ML_DIR, BRAIN_TISSUES, DATA_DIR, RES_DIR
from src.features import (
    PROTEIN_BIOPHYSICS_EXTENDED, PROTEIN_DEGRADATION,
    TRANSCRIPT_STRUCTURE, TRANSLATION_EFFICIENCY,
    SUBCELLULAR_LOCATION, COMPLEX_MEMBERSHIP, MIRNA_REGULATION, UORF_FEATURES, RBP_FEATURES,
    ALL_FEATURES_V4
)
from src.utils import (
    section,
    compute_metrics,
    bootstrap_ci,
    cluster_bootstrap_ci,
    get_consensus_params
)

FIG_DIR = RES_DIR / "figures"
json_path = ML_DIR / 'params.json'

# ML params
N_FOLDS = 5
N_BOOTSTRAP = 1000
RNA_HIGH = 0.7
RNA_LOW = 0.3

FT_REQUIRED = False
DROP_SECRETED_SUPPRESSED = False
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
    print("Loaded: master_feature_matrix.csv")

# are secreted = IHC blind. Analysis doesn't support this at the statistical level, although trend is definitely there:
# secreted proteins are not where antibody-based techniques generally shine.
if DROP_SECRETED_SUPPRESSED:
    list_g = pd.read_csv(DATA_DIR / "list_secreted_suppressed.csv")["ensembl_id"].tolist()
    df = df[~df["ensembl_id"].isin(list_g)]
print(f"Shape: {df.shape}")
print(f"Target balance: {df['y_bin'].mean():.1%} detected")

FEATURES = [f for f in ALL_FEATURES_V4 if f in df.columns]
FEATURES_WITH_RNA = ["rna_rank"] + [f for f in FEATURES if f != "rna_rank"]
# Deduplicate
FEATURES_WITH_RNA = list(dict.fromkeys(FEATURES_WITH_RNA))

# Feature groups
FEATURE_GROUPS = {
    "protein_biophysics": [f for f in PROTEIN_BIOPHYSICS_EXTENDED if f in df.columns],
    "protein_degradation": [f for f in PROTEIN_DEGRADATION if f in df.columns],
    "transcript_structure": [f for f in TRANSCRIPT_STRUCTURE if f in df.columns],
    "translation_efficiency": [f for f in TRANSLATION_EFFICIENCY if f in df.columns],
    "subcellular_location": [f for f in SUBCELLULAR_LOCATION if f in df.columns],
    "complex_membership": [f for f in COMPLEX_MEMBERSHIP if f in df.columns],
    "mirna_regulation": [f for f in MIRNA_REGULATION if f in df.columns],
    "uOrf": [f for f in UORF_FEATURES if f in df.columns],
    "rbp": [f for f in RBP_FEATURES if f in df.columns]
}

# Measurement artifact features (localization flags that may reflect IHC blindspots)
MEASUREMENT_ARTIFACT = FEATURE_GROUPS["subcellular_location"]

# Biological regulation features (everything else)
BIOLOGICAL_REGULATION = [f for f in FEATURES if f not in MEASUREMENT_ARTIFACT]

print(f"Features: {len(FEATURES)} gene + rna_rank = {len(FEATURES_WITH_RNA)} total")


# ===================================================================
# STEP 1: 5-fold GroupKFold cross-validation (The strictest version-grouping by genes)
# ===================================================================
section("Step 1: 5-fold GroupKFold cross-validation")

# Assign each gene to a fold
genes = df["ensembl_id"].values
gkf = GroupKFold(n_splits=N_FOLDS)

# Store out-of-fold predictions for EVERY row
df["p_detected_oof"] = np.nan
df["fold"] = -1

# Define model configurations to evaluate
MODEL_CONFIGS = {
    "RNA only": ["rna_rank"],
    "RNA + sequence": ["rna_rank"] + [
        f for f in (FEATURE_GROUPS["protein_biophysics"]
                    + FEATURE_GROUPS["protein_degradation"]
                    + FEATURE_GROUPS["transcript_structure"]
                    + FEATURE_GROUPS["translation_efficiency"])
        if f in df.columns
    ],
    "RNA + all features": FEATURES_WITH_RNA,
    "Gene features only": FEATURES,
    "Localization only": MEASUREMENT_ARTIFACT,
    "Gene features (no localization)": BIOLOGICAL_REGULATION,
    "RNA + localization only": ["rna_rank"] + MEASUREMENT_ARTIFACT,
    "RNA + gene (no localization)": ["rna_rank"] + BIOLOGICAL_REGULATION
}

# Remove duplicates within each config
MODEL_CONFIGS = {k: list(dict.fromkeys(v)) for k, v in MODEL_CONFIGS.items()}


PARAM_DIST = {
    'learning_rate': loguniform(0.01, 0.2),
    'max_iter': randint(100, 800),
    'max_depth': randint(3, 15),
    'min_samples_leaf': randint(20, 100),
    'l2_regularization': loguniform(1e-4, 10.0)
}

N_ITER_SEARCH = 30
# Cross-validate all configs
cv_results = {name: [] for name in MODEL_CONFIGS}


if FT_REQUIRED:
    best_params_per_fold = {name: [] for name in MODEL_CONFIGS}
    all_fold_params = []

    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(df, groups=genes)): # Important for this model
        print(f"\nFold {fold_i + 1}/{N_FOLDS}: "
              f"train={len(train_idx):,} test={len(test_idx):,} "
              f"test_genes={df.iloc[test_idx]['ensembl_id'].nunique():,}")

        df.iloc[test_idx, df.columns.get_loc("fold")] = fold_i

        y_tr = df.iloc[train_idx]["y_bin"]
        y_te = df.iloc[test_idx]["y_bin"]

        # We need the gene groups for the training subset to prevent
        # inner-loop leakage during hyperparameter tuning
        train_genes = df.iloc[train_idx]["ensembl_id"].values

        # Inner loop
        gkf_inner = GroupKFold(n_splits=3)

        for name, feats in MODEL_CONFIGS.items():
            X_tr = df.iloc[train_idx][feats]
            X_te = df.iloc[test_idx][feats]

            base_clf = HistGradientBoostingClassifier(random_state=42)

            search = RandomizedSearchCV(
                estimator=base_clf,
                param_distributions=PARAM_DIST,
                n_iter=N_ITER_SEARCH,
                cv=gkf_inner,
                scoring='roc_auc',
                n_jobs=-1,
                random_state=42
            )

            search.fit(X_tr, y_tr, groups=train_genes)

            # Extract the best model found in the inner loop
            best_clf = search.best_estimator_
            best_params_per_fold[name].append(search.best_params_)

            # Predict on the outer loop's test set using this tuned model
            proba = best_clf.predict_proba(X_te)[:, 1]
            pred = (proba >= 0.5).astype(int)

            metrics = compute_metrics(y_te.values, proba, pred)
            metrics["fold"] = fold_i
            cv_results[name].append(metrics)

            print(f"-> {name}: tuned AUC = {metrics['roc_auc']:.4f}")

            # Store OOF predictions for the full model
            if name == "RNA + all features":
                df.iloc[test_idx, df.columns.get_loc("p_detected_oof")] = proba
                all_fold_params.append(search.best_params_)
    GLOBAL_TUNED_PARAMS = get_consensus_params(all_fold_params)
    print(f"Consensus Parameters for Global Model: {GLOBAL_TUNED_PARAMS}")
    with open(json_path, 'w') as f:
        json.dump(GLOBAL_TUNED_PARAMS, f)
else:
    with open(json_path, 'r') as f:
        GLOBAL_TUNED_PARAMS = json.load(f)

    # json turns ints to floats -cast back
    for k in ('max_iter', 'max_depth', 'min_samples_leaf'):
        if k in GLOBAL_TUNED_PARAMS:
            GLOBAL_TUNED_PARAMS[k] = int(GLOBAL_TUNED_PARAMS[k])

    GLOBAL_TUNED_PARAMS['random_state'] = 42
    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(df, groups=genes)):
        print(f"Fold {fold_i + 1}/{N_FOLDS}: "
              f"train={len(train_idx):,} test={len(test_idx):,} "
              f"test_genes={df.iloc[test_idx]['ensembl_id'].nunique():,}")

        df.iloc[test_idx, df.columns.get_loc("fold")] = fold_i

        y_tr = df.iloc[train_idx]["y_bin"]
        y_te = df.iloc[test_idx]["y_bin"]

        for name, feats in MODEL_CONFIGS.items():
            X_tr = df.iloc[train_idx][feats]
            X_te = df.iloc[test_idx][feats]

            clf = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
            clf.fit(X_tr, y_tr)
            proba = clf.predict_proba(X_te)[:, 1]
            pred = (proba >= 0.5).astype(int)

            metrics = compute_metrics(y_te.values, proba, pred)
            metrics["fold"] = fold_i
            cv_results[name].append(metrics)

            if name == "RNA + all features":
                df.iloc[test_idx, df.columns.get_loc("p_detected_oof")] = proba


# Summarise CV results
print(f"{'Model':<30s} {'ROC-AUC':>12s} {'PR-AUC':>12s} {'Brier':>12s} {'MCC':>12s} {'Accuracy':>10s}")
print("-" * 78)

cascade_summary = []
for name, fold_metrics in cv_results.items():
    mdf = pd.DataFrame(fold_metrics)
    row = {"model": name, "n_features": len(MODEL_CONFIGS[name])}
    for metric in ["roc_auc", "pr_auc", "brier", "log_loss", "mcc", "balanced_acc", "f1"]:
        row[f"{metric}_mean"] = mdf[metric].mean()
        row[f"{metric}_std"] = mdf[metric].std()
    cascade_summary.append(row)

    print(f"{name:<28s} "
          f"{row['roc_auc_mean']:.4f}±{row['roc_auc_std']:.4f} "
          f"{row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} "
          f"{row['brier_mean']:.4f}±{row['brier_std']:.4f} "
          f"{row['mcc_mean']:.3f}±{row['mcc_std']:.3f} "
          f"{row['balanced_acc_mean']:.3f}±{row['balanced_acc_std']:.3f}")

cascade_df = pd.DataFrame(cascade_summary)
cascade_df.to_csv(ML_DIR / "cv_cascade.csv", index=False)

# Bootstrap CI on pooled OOF predictions (full model)
oof_valid = df["p_detected_oof"].notna()
y_oof = df.loc[oof_valid, "y_bin"].values
p_oof = df.loc[oof_valid, "p_detected_oof"].values

roc_ci = bootstrap_ci(y_oof, p_oof, roc_auc_score, n_boot=N_BOOTSTRAP)
pr_ci = bootstrap_ci(y_oof, p_oof, average_precision_score, n_boot=N_BOOTSTRAP)
print(f"\nPooled OOF (full model):")
print(f"ROC-AUC: {roc_auc_score(y_oof, p_oof):.4f}  95% CI [{roc_ci[0]:.4f}, {roc_ci[1]:.4f}]")
print(f"PR-AUC:  {average_precision_score(y_oof, p_oof):.4f}  95% CI [{pr_ci[0]:.4f}, {pr_ci[1]:.4f}]")

genes_oof = df.loc[oof_valid, "ensembl_id"].values
roc_pt, roc_lo, roc_hi = cluster_bootstrap_ci(y_oof, p_oof, genes_oof,
                                              roc_auc_score, n_boot=N_BOOTSTRAP)
pr_pt, pr_lo, pr_hi   = cluster_bootstrap_ci(y_oof, p_oof, genes_oof,
                                              average_precision_score, n_boot=N_BOOTSTRAP)
print(f"ROC-AUC: {roc_pt:.4f}  gene-clustered 95% CI [{roc_lo:.4f}, {roc_hi:.4f}]")
print(f"PR-AUC:  {pr_pt:.4f}  gene-clustered 95% CI [{pr_lo:.4f}, {pr_hi:.4f}]")


# ===================================================================
# STEP 2: Calibration assessment
# ===================================================================
section("Step 2: Calibration")

brier_oof = brier_score_loss(y_oof, p_oof)
print(f"Brier score (OOF): {brier_oof:.4f}")

prob_true, prob_pred = calibration_curve(y_oof, p_oof, n_bins=10, strategy="uniform")

bin_counts = np.histogram(p_oof, bins=10, range=(0, 1))[0]
ece = np.sum(np.abs(prob_true - prob_pred) * (bin_counts[bin_counts > 0] / len(p_oof)))
print(f"ECE (10 bins): {ece:.4f}")

print("\nCalibration table:")
print(f"{'Predicted':>10s} {'Actual':>10s} {'Diff':>10s}")
for pp, pt in zip(prob_pred, prob_true):
    print(f"{pp:10.3f} {pt:10.3f} {pt - pp:+10.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(prob_pred, prob_true, "s-", label=f"Model (ECE={ece:.3f})")
ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
ax1.set_xlabel("Mean predicted probability")
ax1.set_ylabel("Fraction of positives")
ax1.set_title("Calibration curve (out-of-fold)")
ax1.legend()

ax2.hist(p_oof[y_oof == 0], bins=50, alpha=0.5, label="Not detected", density=True)
ax2.hist(p_oof[y_oof == 1], bins=50, alpha=0.5, label="Detected", density=True)
ax2.set_xlabel("Predicted P(detected)")
ax2.set_ylabel("Density")
ax2.set_title("Score distribution by class")
ax2.legend()

plt.tight_layout()
fig.savefig(FIG_DIR / "fig_calibration.png", dpi=300)
plt.close()


# ===================================================================
# STEP 3: Ablative and additive feature group importance (CV'd)
# ===================================================================
section("Step 3: Feature group importance (ablative + additive, CV'd)")

# ablative: remove each group from the full model -> how much does AUC drop?
# additive: add each group to RNA-only -> how much does AUC rise?
full_consensus_aucs = []
for fold_i, (train_idx, test_idx) in enumerate(gkf.split(df, groups=genes)):
    clf_fc = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
    clf_fc.fit(df.iloc[train_idx][FEATURES_WITH_RNA], df.iloc[train_idx]["y_bin"])
    proba_fc = clf_fc.predict_proba(df.iloc[test_idx][FEATURES_WITH_RNA])[:, 1]
    full_consensus_aucs.append(roc_auc_score(df.iloc[test_idx]["y_bin"], proba_fc))

ablation_rows = []
addition_rows = []

rna_only_aucs = [m["roc_auc"] for m in cv_results["RNA only"]]

for group_name, group_cols in FEATURE_GROUPS.items():
    if not group_cols:
        continue
    remaining = [f for f in FEATURES_WITH_RNA if f not in group_cols]
    additive = ["rna_rank"] + group_cols

    abl_fold_aucs = []
    add_fold_aucs = []

    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(df, groups=genes)):
        y_tr = df.iloc[train_idx]["y_bin"]
        y_te = df.iloc[test_idx]["y_bin"]

        # Ablative
        clf_abl = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
        clf_abl.fit(df.iloc[train_idx][remaining], y_tr)
        proba_abl = clf_abl.predict_proba(df.iloc[test_idx][remaining])[:, 1]
        abl_fold_aucs.append(roc_auc_score(y_te, proba_abl))

        # Additive
        clf_add = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
        clf_add.fit(df.iloc[train_idx][additive], y_tr)
        proba_add = clf_add.predict_proba(df.iloc[test_idx][additive])[:, 1]
        add_fold_aucs.append(roc_auc_score(y_te, proba_add))

    # Ablative: delta = full - ablated (positive = group helps)
    abl_deltas = [f - a for f, a in zip(full_consensus_aucs, abl_fold_aucs)]
    ablation_rows.append({
        "group": group_name,
        "n_features": len(group_cols),
        "direction": "ablative",
        "delta_mean": np.mean(abl_deltas),
        "delta_std": np.std(abl_deltas),
        "auc_without_mean": np.mean(abl_fold_aucs),
        "auc_without_std": np.std(abl_fold_aucs),
    })

    # Additive: delta = (RNA + group) - RNA-only (positive = group adds value)
    add_deltas = [a - r for a, r in zip(add_fold_aucs, rna_only_aucs)]
    addition_rows.append({
        "group": group_name,
        "n_features": len(group_cols),
        "direction": "additive",
        "delta_mean": np.mean(add_deltas),
        "delta_std": np.std(add_deltas),
        "auc_with_rna_mean": np.mean(add_fold_aucs),
        "auc_with_rna_std": np.std(add_fold_aucs),
    })

    print(f"  {group_name:25s}  "
          f"ablative delta={np.mean(abl_deltas):+.4f}±{np.std(abl_deltas):.4f}  "
          f"additive delta={np.mean(add_deltas):+.4f}±{np.std(add_deltas):.4f}")

abl_df = pd.DataFrame(ablation_rows).sort_values("delta_mean", ascending=False)
add_df = pd.DataFrame(addition_rows).sort_values("delta_mean", ascending=False)
importance_df = pd.concat([abl_df, add_df], ignore_index=True)
importance_df.to_csv(ML_DIR / "feature_group_importance.csv", index=False)

# ===================================================================
# STEP 4: Permutation importance (on fold-0 held-out data)
# ===================================================================
section("Step 4: Permutation importance")

# Train on folds 1-4, test on fold 0
fold0_mask = df["fold"] == 0
X_tr_perm = df[~fold0_mask][FEATURES_WITH_RNA]
y_tr_perm = df[~fold0_mask]["y_bin"]
X_te_perm = df[fold0_mask][FEATURES_WITH_RNA]
y_te_perm = df[fold0_mask]["y_bin"]

clf_perm = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
clf_perm.fit(X_tr_perm, y_tr_perm)

perm_result = permutation_importance(
    clf_perm, X_te_perm, y_te_perm,
    n_repeats=10, n_jobs=-1, scoring="roc_auc",
)

perm_df = pd.DataFrame({
    "feature": FEATURES_WITH_RNA,
    "importance_mean": perm_result.importances_mean,
    "importance_std": perm_result.importances_std,
}).sort_values("importance_mean", ascending=False)

print("Top 20 features:")
print(perm_df.head(20).to_string(index=False))
perm_df.to_csv(ML_DIR / "perm_importance_detection.csv", index=False)


# ===================================================================
# STEP 5: Discordance scoring (out-of-fold, unbiased)
# ===================================================================
section("Step 5: Discordance scores (out-of-fold)")

df["discordance_residual"] = df["y_bin"] - df["p_detected_oof"]

df["discord_cat"] = "concordant"
df.loc[(df["rna_rank"] > RNA_HIGH) & (df["protein_score"] == 0), "discord_cat"] = "suppressed"
df.loc[(df["rna_rank"] < RNA_LOW) & (df["protein_score"] > 0), "discord_cat"] = "stabilised"
df.loc[(df["rna_rank"] > RNA_HIGH) & (df["protein_score"] > 0), "discord_cat"] = "concordant_pos"
df.loc[(df["rna_rank"] < RNA_LOW) & (df["protein_score"] == 0), "discord_cat"] = "concordant_neg"

print("Residual distribution (OOF, unbiased):")
print(f"mean: {df['discordance_residual'].mean():.4f}")
print(f"std: {df['discordance_residual'].std():.4f}")
print(f"median: {df['discordance_residual'].median():.4f}")
print(f"\nCategories:\n{df['discord_cat'].value_counts()}")


# ===================================================================
# STEP 6: Gene-level discordance atlas
# ===================================================================
section("Step 6: Gene-level atlas")

gene_profiles = df.groupby("ensembl_id").agg(
    gene_symbol=("gene_symbol", "first"),
    n_observations=("ensembl_id", "size"),
    n_tissues=("ts_tissue", "nunique"),
    n_cell_types=("ts_cell_type", "nunique"),
    mean_rna_rank=("rna_rank", "mean"),
    detection_rate=("y_bin", "mean"),
    mean_protein_score=("protein_score", "mean"),
    mean_p_detected=("p_detected_oof", "mean"),
    mean_residual=("discordance_residual", "mean"),
    std_residual=("discordance_residual", "std"),
    n_suppressed=("discord_cat", lambda x: (x == "suppressed").sum()),
    n_concordant_pos=("discord_cat", lambda x: (x == "concordant_pos").sum()),
    n_stabilised=("discord_cat", lambda x: (x == "stabilised").sum()),
).reset_index()

# Suppression rate among high-RNA observations
high_rna = df[df["rna_rank"] > RNA_HIGH]
supp_rate = high_rna.groupby("ensembl_id")["y_bin"].agg(
    suppression_rate=lambda x: 1 - x.mean(),
    n_high_rna="size",
)
gene_profiles = gene_profiles.merge(supp_rate, on="ensembl_id", how="left")
gene_profiles["protein_confidence"] = 1.0 - gene_profiles["suppression_rate"].fillna(0.5)

gene_profiles["gene_class"] = "variable"
gene_profiles.loc[gene_profiles["suppression_rate"] > 0.8, "gene_class"] = "consistently_suppressed"
gene_profiles.loc[gene_profiles["suppression_rate"] < 0.2, "gene_class"] = "consistently_concordant"
gene_profiles.loc[gene_profiles["suppression_rate"].isna(), "gene_class"] = "low_expression"

print("Gene classes:")
print(gene_profiles["gene_class"].value_counts())

gene_profiles.to_csv(ML_DIR / "gene_discordance_profiles.csv", index=False)

score_cols = [
    "ensembl_id", "gene_symbol", "ts_tissue", "ts_cell_type",
    "rna_rank", "protein_score", "y_bin", "p_detected_oof",
    "discordance_residual", "discord_cat", "fold",
]
df[score_cols].to_csv(ML_DIR / "discordance_scores.csv", index=False)


# ===================================================================
# STEP 7: Tissue-specific models (CV'd within tissues)
# ===================================================================
section("Step 7: Tissue-specific models")

tissue_results = []
tissue_imp_rows = []

for tissue, grp in df.groupby("ts_tissue"):
    if len(grp) < 2000:
        continue

    tissue_genes = grp["ensembl_id"].values
    gkf_t = GroupKFold(n_splits=min(N_FOLDS, grp["ensembl_id"].nunique() // 100))

    fold_aucs = []
    for tr_t, te_t in gkf_t.split(grp, groups=tissue_genes):
        X_tr = grp.iloc[tr_t][FEATURES_WITH_RNA]
        y_tr = grp.iloc[tr_t]["y_bin"]
        X_te = grp.iloc[te_t][FEATURES_WITH_RNA]
        y_te = grp.iloc[te_t]["y_bin"]

        clf_t = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
        clf_t.fit(X_tr, y_tr)
        proba_t = clf_t.predict_proba(X_te)[:, 1]

        try:
            fold_aucs.append(roc_auc_score(y_te, proba_t))
        except ValueError:
            continue

    if not fold_aucs:
        continue

    tissue_results.append({
        "tissue": tissue,
        "n_obs": len(grp),
        "detection_rate": grp["y_bin"].mean(),
        "roc_auc_mean": np.mean(fold_aucs),
        "roc_auc_std": np.std(fold_aucs),
    })

    # Permutation importance (single retrain on 80% for speed)
    from sklearn.model_selection import GroupShuffleSplit
    gss_t = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42)
    tr_t, te_t = next(gss_t.split(grp, groups=tissue_genes))
    clf_ti = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
    clf_ti.fit(grp.iloc[tr_t][FEATURES_WITH_RNA], grp.iloc[tr_t]["y_bin"])
    perm_t = permutation_importance(
        clf_ti, grp.iloc[te_t][FEATURES_WITH_RNA], grp.iloc[te_t]["y_bin"],
        n_repeats=5, n_jobs=-1, scoring="roc_auc",
    )
    for i, feat in enumerate(FEATURES_WITH_RNA):
        tissue_imp_rows.append({
            "tissue": tissue, "feature": feat,
            "importance": perm_t.importances_mean[i],
        })

tissue_res_df = pd.DataFrame(tissue_results).sort_values("roc_auc_mean", ascending=False)
tissue_imp_df = pd.DataFrame(tissue_imp_rows)

print("Tissue-specific detection models (CV'd):")
for _, r in tissue_res_df.iterrows():
    print(f"{r['tissue']:20s}  AUC={r['roc_auc_mean']:.4f}±{r['roc_auc_std']:.4f}  "
          f"n={r['n_obs']:,}")

tissue_res_df.to_csv(ML_DIR / "tissue_detection_models.csv", index=False)
tissue_imp_df.to_csv(ML_DIR / "tissue_feature_importance.csv", index=False)


# ===================================================================
# STEP 8: LOTO + brain-as-unit sensitivity
# ===================================================================
section("Step 8: Leave-one-tissue-out (+ brain sensitivity)")

tissues = df["ts_tissue"].unique()
loto_results = []

for holdout in tissues:
    train_loto = df[df["ts_tissue"] != holdout]
    test_loto = df[df["ts_tissue"] == holdout]
    if len(test_loto) < 100:
        continue

    clf_l = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
    clf_l.fit(train_loto[FEATURES_WITH_RNA], train_loto["y_bin"])
    proba_l = clf_l.predict_proba(test_loto[FEATURES_WITH_RNA])[:, 1]

    try:
        metrics_l = compute_metrics(test_loto["y_bin"].values, proba_l)
    except ValueError:
        continue

    loto_results.append({"holdout_tissue": holdout, "n_test": len(test_loto),
                          "detection_rate": test_loto["y_bin"].mean(),
                          **metrics_l})

loto_df = pd.DataFrame(loto_results).sort_values("roc_auc", ascending=False)

print("Standard LOTO:")
for _, r in loto_df.iterrows():
    print(f"{r['holdout_tissue']:20s}  AUC={r['roc_auc']:.4f}  "
          f"Brier={r['brier']:.4f}  n={r['n_test']:,}")
print(f"\n Mean AUC: {loto_df['roc_auc'].mean():.4f} ± {loto_df['roc_auc'].std():.4f}")

# Sensitivity: hold out all brain regions together
brain_tissues = [t for t in tissues if t in BRAIN_TISSUES]
non_brain_tissues = [t for t in tissues if t not in BRAIN_TISSUES]

train_no_brain = df[~df["ts_tissue"].isin(brain_tissues)]
test_brain = df[df["ts_tissue"].isin(brain_tissues)]

if len(test_brain) > 0 and len(train_no_brain) > 0:
    clf_nb = HistGradientBoostingClassifier(**GLOBAL_TUNED_PARAMS)
    clf_nb.fit(train_no_brain[FEATURES_WITH_RNA], train_no_brain["y_bin"])
    proba_nb = clf_nb.predict_proba(test_brain[FEATURES_WITH_RNA])[:, 1]
    roc_nb = roc_auc_score(test_brain["y_bin"], proba_nb)
    brier_nb = brier_score_loss(test_brain["y_bin"], proba_nb)

    print(f"\nBrain-as-unit holdout (train on non-brain only):")
    print(f"AUC={roc_nb:.4f}  Brier={brier_nb:.4f}  n={len(test_brain):,}")

    # Per brain region within that holdout
    for bt in brain_tissues:
        bt_test = test_brain[test_brain["ts_tissue"] == bt]
        if len(bt_test) > 0:
            roc_bt = roc_auc_score(bt_test["y_bin"], proba_nb[test_brain["ts_tissue"] == bt])
            print(f"      {bt:20s}  AUC={roc_bt:.4f}  n={len(bt_test):,}")

loto_df.to_csv(ML_DIR / "loto_detection.csv", index=False)


# ===================================================================
# STEP 9: Figures
# ===================================================================
section("Generating figures")

# Fig 1: Cascade with error bars
fig, ax = plt.subplots(figsize=(8, 4))
cascade_plot = cascade_df.sort_values("roc_auc_mean")
ax.barh(cascade_plot["model"], cascade_plot["roc_auc_mean"],
        xerr=cascade_plot["roc_auc_std"], color="steelblue",
        ecolor="gray", capsize=3)
ax.set_xlabel("ROC-AUC (5-fold CV, mean ± std)")
ax.set_title("Detection model: what does each layer of information add?")
ax.set_xlim(0.5, cascade_plot["roc_auc_mean"].max() + 0.02)
for i, (_, row) in enumerate(cascade_plot.iterrows()):
    ax.text(row["roc_auc_mean"] + row["roc_auc_std"] + 0.002, i,
            f"{row['roc_auc_mean']:.3f}", va="center", fontsize=9)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_cascade.png", dpi=300)
plt.close()

# Fig 2: Ablative + additive importance side by side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

abl_sorted = abl_df.sort_values("delta_mean", ascending=True)
ax1.barh(abl_sorted["group"], abl_sorted["delta_mean"],
         xerr=abl_sorted["delta_std"], color="coral", ecolor="gray", capsize=3)
ax1.set_xlabel("delta AUC when removed (ablative)")
ax1.set_title("Ablative: what hurts when removed?")
ax1.axvline(0, color="black", linewidth=0.5)

add_sorted = add_df.sort_values("delta_mean", ascending=True)
ax2.barh(add_sorted["group"], add_sorted["delta_mean"],
         xerr=add_sorted["delta_std"], color="steelblue", ecolor="gray", capsize=3)
ax2.set_xlabel("delta AUC when added to RNA-only (additive)")
ax2.set_title("Additive: what helps when added?")
ax2.axvline(0, color="black", linewidth=0.5)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig_ablation_detection.png", dpi=300)
plt.close()

# Fig 3: Permutation importance
fig, ax = plt.subplots(figsize=(8, 7))
top20 = perm_df.head(20).sort_values("importance_mean")
ax.barh(top20["feature"], top20["importance_mean"],
        xerr=top20["importance_std"], color="steelblue", ecolor="gray", capsize=2)
ax.set_xlabel("Permutation importance (mean std)")
ax.set_title("Top 20 features for protein detection")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_perm_importance_detection.png", dpi=300)
plt.close()

# Fig 4: Tissue heatmap
pivot = tissue_imp_df.pivot_table(
    index="tissue", columns="feature", values="importance", aggfunc="mean")
top_feats = pivot.mean().nlargest(15).index
fig, ax = plt.subplots(figsize=(12, 7))
sns.heatmap(pivot[top_feats], cmap="YlOrRd", ax=ax, linewidths=0.5)
ax.set_title("Detection drivers vary by tissue")
ax.set_ylabel("")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_tissue_feature_heatmap.png", dpi=300)
plt.close()

# Fig 5: Protein confidence distribution
fig, ax = plt.subplots(figsize=(8, 5))
valid_genes = gene_profiles[gene_profiles["n_high_rna"] >= 5]
ax.hist(valid_genes["protein_confidence"], bins=50, color="steelblue", edgecolor="white")
ax.set_xlabel("Protein confidence (1 - suppression rate)")
ax.set_ylabel("Number of genes")
ax.set_title(f"Gene-level protein confidence (n={len(valid_genes):,} genes with >=5 high-RNA obs)")
ax.axvline(0.2, color="red", linestyle="--", alpha=0.7, label="Low confidence")
ax.axvline(0.8, color="green", linestyle="--", alpha=0.7, label="High confidence")
ax.legend()
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_protein_confidence_distribution.png", dpi=300)
plt.close()

# Fig 6: LOTO
fig, ax = plt.subplots(figsize=(8, 5))
loto_sorted = loto_df.sort_values("roc_auc")
colors = ["red" if t in brain_tissues else "steelblue" for t in loto_sorted["holdout_tissue"]]
ax.barh(loto_sorted["holdout_tissue"], loto_sorted["roc_auc"], color=colors)
ax.set_xlabel("ROC-AUC")
ax.set_title("Leave-one-tissue-out (red = brain regions)")
ax.axvline(loto_df["roc_auc"].mean(), color="black", linestyle="--",
           label=f"Mean = {loto_df['roc_auc'].mean():.3f}")
ax.legend()
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_loto.png", dpi=200)
plt.close()

# Fig 7: Residual distribution
fig, ax = plt.subplots(figsize=(8, 5))
for cat, color in [("concordant_pos", "green"), ("suppressed", "red"),
                    ("concordant_neg", "blue"), ("stabilised", "orange")]:
    sub = df[df["discord_cat"] == cat]["discordance_residual"].dropna()
    if len(sub) > 100:
        ax.hist(sub, bins=50, alpha=0.4, label=f"{cat} (n={len(sub):,})",
                density=True, color=color)
ax.set_xlabel("Discordance residual (actual - predicted, OOF)")
ax.set_ylabel("Density")
ax.set_title("Out-of-fold residuals by concordance category")
ax.legend(fontsize=8)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_residual_distribution.png", dpi=200)
plt.close()


# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")
full_row = cascade_df[cascade_df["model"] == "RNA + all features"].iloc[0]
rna_row = cascade_df[cascade_df["model"] == "RNA only"].iloc[0]
gene_row = cascade_df[cascade_df["model"] == "Gene features only"].iloc[0]
#  ±
print("Detection model (5-fold GroupKFold CV):")
print(f"RNA only:   ROC={rna_row['roc_auc_mean']:.4f}±{rna_row['roc_auc_std']:.4f}")
print(f"RNA + all:  ROC={full_row['roc_auc_mean']:.4f}±{full_row['roc_auc_std']:.4f}")
print(f"Gene only (no RNA):ROC={gene_row['roc_auc_mean']:.4f}±{gene_row['roc_auc_std']:.4f}")
print(f"delta RNA->full:  {full_row['roc_auc_mean'] - rna_row['roc_auc_mean']:+.4f}")

print(f"\nCalibration: Brier={brier_oof:.4f}  ECE={ece:.4f}")
print(f"Bootstrap 95% CI (ROC): [{roc_ci[0]:.4f}, {roc_ci[1]:.4f}]")

print(f"\nLOTO: mean AUC = {loto_df['roc_auc'].mean():.4f} ± {loto_df['roc_auc'].std():.4f}")
if 'roc_nb' in dir():
    print(f"Brain-as-unit: AUC = {roc_nb:.4f}")

print("\nFeature group importance (ablative delta AUC, CV'd):")
for _, row in abl_df.iterrows():
    print(f"{row['group']:30s}  {row['delta_mean']:+.4f} ± {row['delta_std']:.4f}")

print("\nGene atlas:")
print(gene_profiles["gene_class"].value_counts().to_string())


