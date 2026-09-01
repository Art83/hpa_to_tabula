"""
Analysis: Cross-source validation: Tabula Sapiens -> Brain Atlas.

Train on all Tabula Sapiens data, test on all Brain Atlas data.
This is a stronger generalisation test than LOTO because:
  - Different consortium (Tabula Sapiens Consortium vs Allen Brain Atlas)
  - Different scRNA-seq technology (10x Chromium vs Smart-seq2/10x mix)
  - Different cell-type annotation pipelines
  - Different tissue processing protocols

Gene overlap between sources is expected. The independence
comes from the measurement platform and consortium, not gene identity.
"""

import warnings


import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    roc_auc_score, brier_score_loss,
    classification_report,
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
from src.config import ML_DIR, PROJECT_ROOT, RES_DIR
from src.features import (
    PROTEIN_BIOPHYSICS_EXTENDED, PROTEIN_DEGRADATION,
    TRANSCRIPT_STRUCTURE, TRANSLATION_EFFICIENCY,UORF_FEATURES,RBP_FEATURES,
    SUBCELLULAR_LOCATION, COMPLEX_MEMBERSHIP, MIRNA_REGULATION,
    ALL_FEATURES_V4,
)
from src.utils import (
    section,
    compute_binary_metrics
)


FIG_DIR = RES_DIR / "figures"

N_FOLDS = 5

json_path = ML_DIR / 'params.json'
with open(json_path, 'r') as f:
    TUNED_PARAMS = json.load(f)

# json turns ints to floats cast back
for k in ('max_iter', 'max_depth', 'min_samples_leaf'):
    if k in TUNED_PARAMS:
        TUNED_PARAMS[k] = int(TUNED_PARAMS[k])

TUNED_PARAMS['random_state'] = 42

# ===================================================================
# Load data
# ===================================================================
section("Load data")

parquet_files = sorted(ML_DIR.glob("df_ml_v4_*.parquet"))
if parquet_files:
    df = pd.read_parquet(parquet_files[-1])
    print(f"Loaded: {parquet_files[-1].name}")
else:
    df = pd.read_csv(PROJECT_ROOT / "master_feature_matrix.csv", low_memory=False)
    print("Loaded: master_feature_matrix.csv")

print(f"Shape: {df.shape}")

# Feature lists (same as detection script)
FEATURES = [f for f in ALL_FEATURES_V4 if f in df.columns]
FEATURES_WITH_RNA = list(dict.fromkeys(["rna_rank"] + [f for f in FEATURES if f != "rna_rank"]))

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

# ---------------------------------------------------------------------------
# Split by source
# ---------------------------------------------------------------------------
section("Cross-source split")

is_brain = df["rna_scale"] == "brain_atlas:X"
df_tabula = df[~is_brain].copy()
df_brain = df[is_brain].copy()

print(f"Training set (Tabula Sapiens):  {len(df_tabula):,} obs, "
      f"{df_tabula['ensembl_id'].nunique():,} genes, "
      f"{df_tabula['ts_tissue'].nunique()} tissues")
print(f"Test set (Brain Atlas):         {len(df_brain):,} obs, "
      f"{df_brain['ensembl_id'].nunique():,} genes, "
      f"{df_brain['ts_tissue'].nunique()} tissues")

# Gene overlap
tabula_genes = set(df_tabula["ensembl_id"].unique())
brain_genes = set(df_brain["ensembl_id"].unique())
shared_genes = tabula_genes & brain_genes
tabula_only = tabula_genes - brain_genes
brain_only = brain_genes - tabula_genes

print(f"\nGene overlap:")
print(f"Shared genes:      {len(shared_genes):,}")
print(f"Tabula-only genes: {len(tabula_only):,}")
print(f"Brain-only genes:  {len(brain_only):,}")
print(f"Overlap fraction:  {len(shared_genes) / len(brain_genes):.1%} of brain genes seen in training")

# Target distributions
print(f"\nTarget distributions:")
print(f"Tabula - y_bin: detected={df_tabula['y_bin'].mean():.1%}, "
      f"protein_score: {df_tabula['protein_score'].value_counts().sort_index().to_dict()}")
print(f"Brain - y_bin: detected={df_brain['y_bin'].mean():.1%}, "
      f"protein_score: {df_brain['protein_score'].value_counts().sort_index().to_dict()}")

# Per brain tissue
print(f"\nBrain tissues:")
for tissue, grp in df_brain.groupby("ts_tissue"):
    print(f"{tissue:20s}  n={len(grp):,}  detected={grp['y_bin'].mean():.1%}  "
          f"genes={grp['ensembl_id'].nunique():,}")

# ===================================================================
# STEP 1: Binary detection - cross-source
# ===================================================================
section("Step 1: Binary detection - train Tabula -> test Brain")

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
}
MODEL_CONFIGS = {k: list(dict.fromkeys(v)) for k, v in MODEL_CONFIGS.items()}

y_train = df_tabula["y_bin"]
y_test = df_brain["y_bin"]

cross_source_results = {}

print(f"{'Model':<25s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'Brier':>8s} {'MCC':>8s} {'BalAcc':>8s}")
print("-" * 70)

for name, feats in MODEL_CONFIGS.items():
    X_train = df_tabula[feats]
    X_test = df_brain[feats]

    clf = HistGradientBoostingClassifier(**TUNED_PARAMS)
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = compute_binary_metrics(y_test.values, proba, pred)
    cross_source_results[name] = {"metrics": metrics, "proba": proba, "pred": pred, "clf": clf}

    print(f"  {name:<23s} {metrics['roc_auc']:.4f}   {metrics['pr_auc']:.4f}   "
          f"{metrics['brier']:.4f}   {metrics['mcc']:.3f}   {metrics['balanced_acc']:.3f}")

# Classification report for best model
best_proba = cross_source_results["RNA + all features"]["proba"]
best_pred = cross_source_results["RNA + all features"]["pred"]
print(f"\nClassification report (RNA + all features):")
print(classification_report(y_test, best_pred, target_names=["Not detected", "Detected"]))

# ===================================================================
# STEP 2: Per-brain-tissue breakdown
# ===================================================================
section("Step 2: Per-brain-tissue breakdown (binary)")

tissue_breakdown = []

# Store per-observation predictions for later analysis
df_brain["p_detected_cross"] = best_proba

print(f"{'Tissue':<20s} {'n':>6s} {'DetRate':>8s} {'ROC':>7s} {'PR':>7s} {'Brier':>7s} {'MCC':>7s}")
print("-" * 65)

for tissue in sorted(df_brain["ts_tissue"].unique()):
    mask = df_brain["ts_tissue"] == tissue
    y_t = df_brain.loc[mask, "y_bin"].values
    p_t = best_proba[mask.values]
    pred_t = best_pred[mask.values]

    if len(np.unique(y_t)) < 2:
        continue

    m = compute_binary_metrics(y_t, p_t, pred_t)
    tissue_breakdown.append({"tissue": tissue, "n": mask.sum(),
                             "detection_rate": y_t.mean(), **m})

    print(f"  {tissue:<18s} {mask.sum():>6,} {y_t.mean():>8.3f} "
          f"{m['roc_auc']:>7.4f} {m['pr_auc']:>7.4f} {m['brier']:>7.4f} {m['mcc']:>7.3f}")

tissue_bkdn_df = pd.DataFrame(tissue_breakdown)

# ===================================================================
# STEP 3: Within-Tabula CV baseline (for comparison)
# ===================================================================
section("Step 4: Within-Tabula CV baseline")

# Gene-grouped CV on Tabula only -> establishes ceiling
tabula_genes = df_tabula["ensembl_id"].values
gkf = GroupKFold(n_splits=N_FOLDS)

within_tabula_aucs = []
within_tabula_ord_rhos = []

for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(df_tabula, groups=tabula_genes)):
    # Binary
    clf_wt = HistGradientBoostingClassifier(**TUNED_PARAMS)
    clf_wt.fit(df_tabula.iloc[tr_idx][FEATURES_WITH_RNA], df_tabula.iloc[tr_idx]["y_bin"])
    proba_wt = clf_wt.predict_proba(df_tabula.iloc[te_idx][FEATURES_WITH_RNA])[:, 1]
    within_tabula_aucs.append(roc_auc_score(df_tabula.iloc[te_idx]["y_bin"], proba_wt))

print(f"Within-Tabula CV (gene-grouped, {N_FOLDS}-fold):")
print(f"Binary ROC-AUC:  {np.mean(within_tabula_aucs):.4f} +/- {np.std(within_tabula_aucs):.4f}")

# Cross-source comparison
cs_roc = cross_source_results["RNA + all features"]["metrics"]["roc_auc"]
print(f"\nCross-source (Tabula -> Brain):")
print(f"Binary ROC-AUC:  {cs_roc:.4f}")
print(f"\nDegradation:")
print(f"delta ROC: {cs_roc - np.mean(within_tabula_aucs):+.4f}")

# ===================================================================
# STEP 4: Feature importance
# ===================================================================
section("Step 5: Feature importance (cross-source)")

clf_full = cross_source_results["RNA + all features"]["clf"]

perm_cs = permutation_importance(
    clf_full, df_brain[FEATURES_WITH_RNA], y_test,
    n_repeats=10, random_state=42, n_jobs=-1, scoring="roc_auc",
)

perm_cs_df = pd.DataFrame({
    "feature": FEATURES_WITH_RNA,
    "importance_mean": perm_cs.importances_mean,
    "importance_std": perm_cs.importances_std,
}).sort_values("importance_mean", ascending=False)

print("Top 15 features (cross-source, evaluated on brain):")
print(perm_cs_df.head(15).to_string(index=False))
perm_cs_df.to_csv(ML_DIR / "perm_importance_cross_source.csv", index=False)

# ===================================================================
# STEP 5: Feature group ablation
# ===================================================================
section("Step 6: Feature group ablation (cross-source)")

print(f"{'Group':<28s} {'AUC':>7s} {'delta AUC':>8s}")
print("-" * 48)

full_auc = cross_source_results["RNA + all features"]["metrics"]["roc_auc"]
cs_ablation_rows = []

for group_name, group_cols in FEATURE_GROUPS.items():
    if not group_cols:
        continue
    remaining = [f for f in FEATURES_WITH_RNA if f not in group_cols]

    clf_abl = HistGradientBoostingClassifier(**TUNED_PARAMS)
    clf_abl.fit(df_tabula[remaining], y_train)
    proba_abl = clf_abl.predict_proba(df_brain[remaining])[:, 1]
    auc_abl = roc_auc_score(y_test, proba_abl)
    delta = full_auc - auc_abl

    cs_ablation_rows.append({
        "group": group_name,
        "n_features": len(group_cols),
        "auc_without": auc_abl,
        "delta_auc": delta,
    })

    print(f"  -{group_name:<26s} {auc_abl:.4f}  {delta:+.4f}")

cs_ablation_df = pd.DataFrame(cs_ablation_rows).sort_values("delta_auc", ascending=False)

# ===================================================================
# STEP 6: Gene-level transfer analysis
# ===================================================================
section("Step 7: Gene-level transfer analysis")

# For each gene in brain: how well does the cross-source prediction work?
gene_transfer = df_brain.groupby("ensembl_id").agg(
    gene_symbol=("gene_symbol", "first"),
    n_observations=("ensembl_id", "size"),
    n_tissues=("ts_tissue", "nunique"),
    detection_rate=("y_bin", "mean"),
    mean_p_detected=("p_detected_cross", "mean"),
    mean_protein_score=("protein_score", "mean")
).reset_index()

# Prediction error per gene
gene_transfer["binary_residual"] = gene_transfer["detection_rate"] - gene_transfer["mean_p_detected"]


# Flag whether gene was seen in Tabula training
gene_transfer["seen_in_training"] = gene_transfer["ensembl_id"].isin(tabula_genes)

print(f"Gene-level transfer summary:")
print(f"Total genes in brain test: {len(gene_transfer):,}")
print(f"Seen in Tabula training:   {gene_transfer['seen_in_training'].sum():,}")
print(f"Novel (brain-only):        {(~gene_transfer['seen_in_training']).sum():,}")

# Compare performance for seen vs novel genes
for label, mask in [("Seen", gene_transfer["seen_in_training"]),
                    ("Novel", ~gene_transfer["seen_in_training"])]:
    sub = gene_transfer[mask]
    if len(sub) < 10:
        continue
    # Reconstruct observation-level for AUC
    obs_mask = df_brain["ensembl_id"].isin(sub["ensembl_id"])
    y_sub = df_brain.loc[obs_mask, "y_bin"].values
    p_sub = best_proba[obs_mask.values]
    if len(np.unique(y_sub)) >= 2:
        auc_sub = roc_auc_score(y_sub, p_sub)
        print(f"  {label} genes: n={len(sub):,}, obs={obs_mask.sum():,}, ROC={auc_sub:.4f}")

# Top over-predicted genes (model expects detection but brain shows none)
overpred = gene_transfer.nlargest(15, "binary_residual")
underpred = gene_transfer.nsmallest(15, "binary_residual")

print(f"\nTop 15 over-predicted genes (protein detected less than expected):")
print(f"{'Gene':>12s} {'DetRate':>8s} {'PredRate':>9s} {'Residual':>9s} {'nObs':>5s}")
for _, r in overpred.iterrows():
    print(f"{r['gene_symbol']:>12s} {r['detection_rate']:>8.3f} {r['mean_p_detected']:>9.3f} "
          f"{r['binary_residual']:>+9.3f} {r['n_observations']:>5d}")

print(f"\nTop 15 under-predicted genes (protein detected more than expected):")
print(f"{'Gene':>12s} {'DetRate':>8s} {'PredRate':>9s} {'Residual':>9s} {'nObs':>5s}")
for _, r in underpred.iterrows():
    print(f"  {r['gene_symbol']:>12s} {r['detection_rate']:>8.3f} {r['mean_p_detected']:>9.3f} "
          f"{r['binary_residual']:>+9.3f} {r['n_observations']:>5d}")

gene_transfer.to_csv(ML_DIR / "gene_transfer_brain.csv", index=False)

# ===================================================================
# STEP 7: Calibration on brain data
# ===================================================================
section("Step 8: Calibration (cross-source)")

brier_cs = brier_score_loss(y_test, best_proba)
prob_true, prob_pred = calibration_curve(y_test, best_proba, n_bins=10, strategy="uniform")

bin_counts = np.histogram(best_proba, bins=10, range=(0, 1))[0]
valid_bins = bin_counts > 0
ece_cs = np.sum(np.abs(prob_true - prob_pred) * (bin_counts[valid_bins] / len(best_proba)))

print(f"Cross-source calibration:")
print(f"Brier: {brier_cs:.4f}")
print(f"ECE: {ece_cs:.4f}")
print(f"\n {'Predicted':>10s} {'Actual':>10s} {'Diff':>10s}")
for pp, pt in zip(prob_pred, prob_true):
    print(f"{pp:10.3f} {pt:10.3f} {pt - pp:+10.3f}")

# ===================================================================
# STEP 8: Comparison with gene-level discordance atlas
# ===================================================================
section("Step 9: Cross-reference with discordance atlas")

# Load gene profiles from detection analysis if available
atlas_path = ML_DIR / "gene_discordance_profiles.csv"
if atlas_path.exists():
    atlas = pd.read_csv(atlas_path)

    # Merge atlas gene_class with brain transfer performance
    gene_transfer_w_class = gene_transfer.merge(
        atlas[["ensembl_id", "gene_class", "protein_confidence", "suppression_rate"]],
        on="ensembl_id", how="left",
    )

    print("Cross-source performance by gene class:")
    for gc, grp in gene_transfer_w_class.groupby("gene_class"):
        obs_mask = df_brain["ensembl_id"].isin(grp["ensembl_id"])
        y_gc = df_brain.loc[obs_mask, "y_bin"].values
        p_gc = best_proba[obs_mask.values]
        if len(np.unique(y_gc)) >= 2 and len(y_gc) >= 50:
            auc_gc = roc_auc_score(y_gc, p_gc)
            print(f"  {gc:<30s}  genes={len(grp):>5,}  obs={len(y_gc):>6,}  "
                  f"ROC={auc_gc:.4f}  det_rate={y_gc.mean():.3f}")

    # Does protein_confidence from Tabula predict brain detection?
    merged = gene_transfer_w_class.dropna(subset=["protein_confidence"])
    if len(merged) > 100:
        rho_conf, pval_conf = spearmanr(merged["protein_confidence"], merged["detection_rate"])
        print(f"\nProtein confidence (from Tabula) vs brain detection rate:")
        print(f"Spearman rho = {rho_conf:.4f}  (p = {pval_conf:.2e}, n = {len(merged):,} genes)")
        print(f"-> {'Strong' if abs(rho_conf) > 0.5 else 'Moderate' if abs(rho_conf) > 0.3 else 'Weak'} "
              f"cross-source transfer of protein confidence scores")
else:
    print("[skip] gene_discordance_profiles.csv not found")

# ===================================================================
# STEP 9: Figures
# ===================================================================
section("Generating figures")

# Fig 1: Cross-source cascade comparison
fig, ax = plt.subplots(figsize=(9, 5))
models = list(MODEL_CONFIGS.keys())
cs_aucs = [cross_source_results[m]["metrics"]["roc_auc"] for m in models]

# Add within-Tabula baseline
labels = models + ["Within-Tabula CV\n(baseline)"]
aucs = cs_aucs + [np.mean(within_tabula_aucs)]
colors = ["steelblue"] * len(models) + ["gray"]
yerrs = [0] * len(models) + [np.std(within_tabula_aucs)]

y_pos = np.arange(len(labels))
ax.barh(y_pos, aucs, xerr=yerrs, color=colors, ecolor="black", capsize=3)
for i, (a, l) in enumerate(zip(aucs, labels)):
    ax.text(a + 0.005, i, f"{a:.3f}", va="center", fontsize=9)
ax.set_yticks(y_pos)
ax.set_yticklabels(labels)
ax.set_xlabel("ROC-AUC")
ax.set_title("Cross-source validation: Tabula Sapiens -> Brain Atlas")
ax.set_xlim(0.5, max(aucs) + 0.05)
ax.axvline(np.mean(within_tabula_aucs), color="gray", linestyle="--", alpha=0.5,
           label=f"Within-Tabula CV = {np.mean(within_tabula_aucs):.3f}")
ax.legend(loc="lower right")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_cross_source_cascade.png", dpi=300)
plt.close()

# Fig 2: Per-tissue breakdown
fig, ax = plt.subplots(figsize=(14, 5))

tissue_sorted = tissue_bkdn_df.sort_values("roc_auc")
ax.barh(tissue_sorted["tissue"], tissue_sorted["roc_auc"], color="steelblue")
ax.set_xlabel("ROC-AUC")
ax.set_title("Binary detection per brain region")
ax.axvline(cs_roc, color="black", linestyle="--",
            label=f"Overall = {cs_roc:.3f}")
ax.legend()
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_cross_source_per_tissue.png", dpi=300)
plt.close()


# Fig 3: Calibration (cross-source vs within-source if available)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(prob_pred, prob_true, "s-", label=f"Cross-source (ECE={ece_cs:.3f})")
ax1.plot([0, 1], [0, 1], "k--", label="Perfect")
ax1.set_xlabel("Mean predicted probability")
ax1.set_ylabel("Fraction of positives")
ax1.set_title("Calibration: Tabula -> Brain")
ax1.legend()

ax2.hist(best_proba[y_test == 0], bins=50, alpha=0.5, label="Not detected", density=True)
ax2.hist(best_proba[y_test == 1], bins=50, alpha=0.5, label="Detected", density=True)
ax2.set_xlabel("Predicted P(detected)")
ax2.set_ylabel("Density")
ax2.set_title("Score distribution by class (brain)")
ax2.legend()

plt.tight_layout()
fig.savefig(FIG_DIR / "fig_cross_source_calibration.png", dpi=300)
plt.close()

# Fig 4: Feature importance comparison (cross-source vs within-source)
within_perm_path = ML_DIR / "perm_importance_detection.csv"
if within_perm_path.exists():
    within_perm = pd.read_csv(within_perm_path)
    comparison = perm_cs_df.merge(
        within_perm[["feature", "importance_mean"]],
        on="feature", suffixes=("_cross", "_within"),
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    top_feats = comparison.nlargest(20, "importance_mean_cross")
    x = np.arange(len(top_feats))
    width = 0.35
    ax.barh(x + width / 2, top_feats["importance_mean_cross"], width,
            label="Cross-source (on brain)", color="coral")
    ax.barh(x - width / 2, top_feats["importance_mean_within"], width,
            label="Within-source (on all)", color="steelblue")
    ax.set_yticks(x)
    ax.set_yticklabels(top_feats["feature"])
    ax.set_xlabel("Permutation importance")
    ax.set_title("Feature importance: cross-source vs within-source")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_cross_source_feature_comparison.png", dpi=300)
    plt.close()

# Fig 5: Protein confidence transfer
if atlas_path.exists():
    merged_plot = gene_transfer_w_class.dropna(subset=["protein_confidence"])
    if len(merged_plot) > 100:
        fig, ax = plt.subplots(figsize=(7, 6))

        # Bin protein_confidence and plot mean detection rate
        merged_plot["conf_bin"] = pd.cut(merged_plot["protein_confidence"],
                                         bins=10, labels=False)
        binned = merged_plot.groupby("conf_bin").agg(
            mean_conf=("protein_confidence", "mean"),
            mean_det=("detection_rate", "mean"),
            n=("ensembl_id", "size"),
        )

        ax.scatter(merged_plot["protein_confidence"], merged_plot["detection_rate"],
                   alpha=0.05, s=5, color="steelblue")
        ax.plot(binned["mean_conf"], binned["mean_det"], "ro-", linewidth=2,
                label="Binned mean", markersize=6)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("Protein confidence (from Tabula training)")
        ax.set_ylabel("Detection rate in brain (test)")
        ax.set_title(f"Cross-source transfer of protein confidence\n"
                     f"(rho = {rho_conf:.3f}, n = {len(merged_plot):,} genes)")
        ax.legend()
        plt.tight_layout()
        fig.savefig(FIG_DIR / "fig_cross_source_confidence_transfer.png", dpi=300)
        plt.close()

print(f"Figures saved to {FIG_DIR}")

# ===================================================================
# STEP 11: Save all results
# ===================================================================
section("Save results")

# Summary table
summary_rows = []
for name, res in cross_source_results.items():
    summary_rows.append({"model": name, "direction": "cross_source_binary",
                         "n_features": len(MODEL_CONFIGS[name]),
                         **res["metrics"]})
summary_rows.append({
    "model": "Within-Tabula CV", "direction": "within_source_binary",
    "roc_auc": np.mean(within_tabula_aucs),
    "roc_auc_std": np.std(within_tabula_aucs),
})

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(ML_DIR / "cross_source_validation.csv", index=False)

tissue_bkdn_df.to_csv(ML_DIR / "cross_source_per_tissue.csv", index=False)
cs_ablation_df.to_csv(ML_DIR / "cross_source_ablation.csv", index=False)


# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")

print("Cross-source validation: Tabula Sapiens → Brain Atlas")
print(f"Training: {len(df_tabula):,} obs ({df_tabula['ts_tissue'].nunique()} tissues)")
print(f"Testing:  {len(df_brain):,} obs ({df_brain['ts_tissue'].nunique()} brain regions)")
print(f"Gene overlap: {len(shared_genes):,} / {len(brain_genes):,} ({len(shared_genes) / len(brain_genes):.1%})")

print(f"\nBinary detection cascade:")
for name in MODEL_CONFIGS:
    m = cross_source_results[name]["metrics"]
    print(f"{name:<25s}  ROC={m['roc_auc']:.4f}  PR={m['pr_auc']:.4f}")
print(f"{'Within-Tabula CV':<25s}  ROC={np.mean(within_tabula_aucs):.4f} +/- {np.std(within_tabula_aucs):.4f}")
delta_roc = cs_roc - np.mean(within_tabula_aucs)
print(f"Cross-source delta:  {delta_roc:+.4f} ROC-AUC")

print(f"\nCalibration: Brier={brier_cs:.4f}  ECE={ece_cs:.4f}")

print(f"\nPer-brain-tissue (binary ROC-AUC):")
for _, r in tissue_bkdn_df.sort_values("roc_auc", ascending=False).iterrows():
    print(f"  {r['tissue']:<20s}  {r['roc_auc']:.4f}")

if atlas_path.exists() and 'rho_conf' in dir():
    print(f"\nProtein confidence transfer: rho = {rho_conf:.4f}")
