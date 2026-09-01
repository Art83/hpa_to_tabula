"""
Five analyses that deepen the basic science component of the atlas.
i.e. characterisation of claimed gene classes from different angles

1. Decompose global Spearman r ~ 0.4
    The global correlation is a Simpson's paradox artefact of
    mixing gene populations with fundamentally different translational
    fates.

2. Formalise bimodality via beta mixture model
    Fit 1-3-component beta mm to the gene-level
    protein confidence distribution.

3. Molecular portrait of concordant vs suppressed genes
    For each of 59 features, compute distributions in concordant vs
    suppressed genes with Cohen's d effect size and FDR-corrected p-values.

4. Tissue concordance characterisation
    Compute per-tissue Spearman r, fraction
    suppressed and fraction concordant.

5. Unexplained suppression = residual analysis as discovery
    Within consistently suppressed genes, identify those whose suppression
    is unexplained by all sequence features (large negative residual
    despite sequence predicting detection).
6. Testing linear vs model that is capable of interactions
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
from src.config import ML_DIR, DATA_DIR, RES_DIR
from src.features import ALL_FEATURES_V4, FEATURE_LABELS
from src.utils import (
    section,
    cohens_d,
    fdr_bh,
    fit_beta_mixture_em
)

FIG_DIR = RES_DIR / "figures"
OUT_DIR = RES_DIR / "tables"
json_path = ML_DIR / 'params.json' # params_old2
with open(json_path, 'r') as f:
    TUNED_PARAMS = json.load(f)

# ===================================================================
# Load data
# ===================================================================
section("Load data")


DROP_SECRETED_SUPPRESSED = False

parquet_files = sorted(ML_DIR.glob("df_ml_v4_*.parquet"))
if parquet_files:
    df = pd.read_parquet(parquet_files[-1])
    print(f"Master matrix: {df.shape}")
else:
    df = pd.read_csv(DATA_DIR / "master_feature_matrix.csv", low_memory=False)
    print(f"Master matrix: {df.shape} (CSV fallback)")

atlas = pd.read_csv(ML_DIR / "gene_discordance_profiles.csv")
print(f"Gene atlas: {len(atlas):,} genes")
print(f"Gene classes:\n{atlas['gene_class'].value_counts().to_string()}")

# Load OOF discordance scores (has discordance_residual column)
scores_path = ML_DIR / "discordance_scores.csv"
if scores_path.exists():
    scores = pd.read_csv(scores_path)
    print(f"OOF scores: {len(scores):,} rows")
else:
    print("WARNING: discordance_scores.csv not found: A5 will use master matrix")
    scores = None


FEATURES = [f for f in ALL_FEATURES_V4 if f in df.columns]
print(f"Features available: {len(FEATURES)}")


df = df.merge(
    atlas[["ensembl_id", "gene_class", "protein_confidence",
           "suppression_rate", "mean_residual"]],
    on="ensembl_id", how="left",
    suffixes=("", "_atlas"),
)

# GEt rid of 402 suppressed/secreted proteins for sensitivity analysis
if DROP_SECRETED_SUPPRESSED:
    list_g = pd.read_csv(DATA_DIR / "list_secreted_suppressed.csv")["ensembl_id"].tolist()
    df = df[~df["ensembl_id"].isin(list_g)]


CLASS_ORDER = ["consistently_concordant", "variable", "consistently_suppressed"]
CLASS_LABELS = {
    "consistently_concordant": "Concordant",
    "variable": "Variable",
    "consistently_suppressed": "Suppressed",
    "low_expression": "Low expr",
}
CLASS_COLORS = {
    "consistently_concordant": "#2ecc71",
    "variable": "#3498db",
    "consistently_suppressed": "#e74c3c",
    "low_expression": "#95a5a6",
}

# ===================================================================
# ANALYSIS 1: Decompose Spearman r by gene class and tissue
# ===================================================================
section("Analysis 1: Decompose global Spearman r ~ 0.4")

# 1a. Global r
r_global, p_global = spearmanr(df["rna_rank"], df["protein_score"])
print(f"Global Spearman rho = {r_global:.4f}  (p = {p_global:.2e},  n = {len(df):,})")

# 1b. By gene class
print("\nBy gene class:")
class_rho = {}
for gc in CLASS_ORDER:
    sub = df[df["gene_class"] == gc]
    if len(sub) < 100:
        continue
    r, p = spearmanr(sub["rna_rank"], sub["protein_score"])
    class_rho[gc] = {"rho": r, "p": p, "n": len(sub),
                     "n_genes": sub["ensembl_id"].nunique()}
    print(f"{CLASS_LABELS[gc]:<15s}  rho = {r:+.4f}  "
          f"p = {p:.2e}  n_obs = {len(sub):,}  n_genes = {sub['ensembl_id'].nunique():,}")

# 1c. By tissue
print("\nBy tissue:")
tissue_rho = {}
for tissue, grp in df.groupby("ts_tissue"):
    if len(grp) < 500:
        continue
    r, p = spearmanr(grp["rna_rank"], grp["protein_score"])
    tissue_rho[tissue] = {"rho": r, "p": p, "n": len(grp)}

tissue_rho_df = pd.DataFrame(tissue_rho).T.sort_values("rho", ascending=False)
for tissue, row in tissue_rho_df.iterrows():
    print(f"{tissue:<20s}  rho = {row['rho']:+.4f}  n = {int(row['n']):,}")

# 1d. Gene class x tissue cross-decomposition
print("\nGene class x tissue cross-decomposition:")
cross_rows = []
for gc in CLASS_ORDER:
    for tissue, grp in df[df["gene_class"] == gc].groupby("ts_tissue"):
        if len(grp) < 50:
            continue
        r, p = spearmanr(grp["rna_rank"], grp["protein_score"])
        cross_rows.append({
            "gene_class": gc,
            "tissue": tissue,
            "rho": r,
            "p": p,
            "n": len(grp),
        })

cross_df = pd.DataFrame(cross_rows)

# Pivot for heatmap
cross_pivot = cross_df.pivot_table(
    index="gene_class", columns="tissue", values="rho", aggfunc="mean"
)

cross_pivot = cross_pivot.reindex(
    [gc for gc in CLASS_ORDER if gc in cross_pivot.index]
)
cross_pivot.index = [CLASS_LABELS.get(i, i) for i in cross_pivot.index]

cross_df.to_csv(OUT_DIR / "A1_rho_decomposition.csv", index=False)

# --- Cross-decomposition summary (supports "preserved across tissues") ---
print("\nWithin-class rho across tissues (mean and SD [min, max], n_tissues):")
for gc in CLASS_ORDER:
    sub = cross_df.loc[cross_df["gene_class"] == gc, "rho"]
    if len(sub):
        print(f"  {CLASS_LABELS.get(gc, gc):28s} "
              f"mean={sub.mean():.3f}  SD={sub.std():.3f}  "
              f"[{sub.min():.3f}, {sub.max():.3f}]  n_tissues={len(sub)}")

rank_by_tissue = (cross_df
                  .pivot_table(index="tissue", columns="gene_class",
                               values="rho", aggfunc="mean")
                  .idxmax(axis=1)
                  .map(lambda gc: CLASS_LABELS.get(gc, gc))
                  .value_counts())
print("\nClass with highest within-class rho, per tissue (n tissues):")
print(rank_by_tissue.to_string())

# --- Figure A1: Three-panel Spearman decomposition ---ρ
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Panel 1: By gene class (bar)
ax = axes[0]
gc_labels = [CLASS_LABELS[gc] for gc in CLASS_ORDER if gc in class_rho]
gc_rhos = [class_rho[gc]["rho"] for gc in CLASS_ORDER if gc in class_rho]
gc_colors = [CLASS_COLORS[gc] for gc in CLASS_ORDER if gc in class_rho]
bars = ax.bar(gc_labels, gc_rhos, color=gc_colors, edgecolor="white",
              linewidth=0.5, width=0.5)
ax.axhline(r_global, color="black", linestyle="--", linewidth=1.2,
           label=f"Global ρ = {r_global:.3f}")
ax.axhline(0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
for bar, rho in zip(bars, gc_rhos):
    ax.text(bar.get_x() + bar.get_width() / 2, rho + 0.01,
            f"{rho:+.3f}", ha="center", va="bottom", fontsize=10,
            fontweight="bold")
ax.set_ylabel("Spearman ρ (RNA rank vs protein score)", fontsize=10)
ax.set_title("By gene class", fontsize=11)
ax.legend(fontsize=9)
ax.set_ylim(-0.1, max(gc_rhos) + 0.12)
ax.tick_params(axis="x", labelsize=10)

# Panel 2: By tissue (horizontal bar) ρ
ax = axes[1]
tdf = tissue_rho_df.copy()
bar_colors_t = ["#e74c3c" if r < 0.2 else "#f39c12" if r < 0.35
else "#2ecc71" for r in tdf["rho"]]
ax.barh(tdf.index, tdf["rho"], color=bar_colors_t, edgecolor="white",
        linewidth=0.3)
ax.axvline(r_global, color="black", linestyle="--", linewidth=1.2,
           label=f"Global ρ = {r_global:.3f}")
ax.axvline(0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
ax.set_xlabel("Spearman ρ", fontsize=10)
ax.set_title("By tissue", fontsize=11)
ax.legend(fontsize=9)
ax.tick_params(axis="y", labelsize=8)

# Panel 3: Gene class x tissue heatmap
ax = axes[2]
# Sort tissue columns by concordant gene rho (descending)
if "Concordant" in cross_pivot.index:
    col_order = cross_pivot.loc["Concordant"].sort_values(ascending=False).index
else:
    col_order = cross_pivot.columns
cross_plot = cross_pivot[col_order]

sns.heatmap(
    cross_plot,
    cmap="RdYlGn", center=0, vmin=-0.2, vmax=0.8,
    ax=ax, linewidths=0.3, linecolor="white",
    cbar_kws={"label": "Spearman ρ", "shrink": 0.7},
    annot=False, fmt=".2f", annot_kws={"size": 6},
)
ax.set_title("Gene class x tissue", fontsize=11)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=7)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

plt.suptitle(
    f"Decomposing global Spearman ρ = {r_global:.3f}:\n"
    "a mixture artefact of gene populations with distinct translational fates",
    fontsize=12, y=1.02,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A1_rho_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# ===================================================================
# ANALYSIS 2: Beta mixture model on protein confidence
# ===================================================================
section("Analysis 2: Beta mixture model on protein confidence")

# Use genes with >=5 high-RNA observations (same filter as gene atlas)
# π β
valid_genes = atlas[atlas["n_high_rna"] >= 5].copy()
pc = valid_genes["protein_confidence"].values.clip(1e-6, 1 - 1e-6)
print(f"Fitting mixture models on {len(pc):,} genes with >=5 high-RNA observations")


results_mix = {}
for k in [1, 2, 3]:
    pi, alphas, betas_, ll, bic, resp = fit_beta_mixture_em(pc, k)
    results_mix[k] = {
        "pi": pi, "alphas": alphas, "betas": betas_,
        "log_lik": ll, "bic": bic, "resp": resp,
    }
    means_k = alphas / (alphas + betas_)
    print(f"\n  K={k}: BIC = {bic:.1f}  log-lik = {ll:.1f}")
    for j in range(k):
        print(f"Component {j + 1}: π={pi[j]:.3f}  "
              f"alpha={alphas[j]:.2f}  β={betas_[j]:.2f}  "
              f"mean={means_k[j]:.3f}")

best_k = min(results_mix, key=lambda k: results_mix[k]["bic"])
print(f"\nBest model: K={best_k} (lowest BIC = {results_mix[best_k]['bic']:.1f})")
print(f"delta BIC (K=1 vs K=2): {results_mix[1]['bic'] - results_mix[2]['bic']:.1f}")
print(f"delta BIC (K=2 vs K=3): {results_mix[2]['bic'] - results_mix[3]['bic']:.1f}")


# Save posterior probabilities for best model
best = results_mix[best_k]
np.save(OUT_DIR/ 'mixture.npy', best)

post_df = valid_genes[["ensembl_id", "gene_symbol", "gene_class",
                       "protein_confidence"]].copy()
for j in range(best_k):
    mean_j = best["alphas"][j] / (best["alphas"][j] + best["betas"][j])
    post_df[f"posterior_k{j + 1}"] = best["resp"][:, j]

# Label components: low-confidence vs high-confidence
comp_means = best["alphas"] / (best["alphas"] + best["betas"])
low_comp = int(np.argmin(comp_means)) + 1
high_comp = int(np.argmax(comp_means)) + 1
post_df["p_suppressed_mixture"] = best["resp"][:, low_comp - 1]
post_df["p_concordant_mixture"] = best["resp"][:, high_comp - 1]

post_df.to_csv(OUT_DIR / "A2_beta_mixture_posteriors.csv", index=False)

# --- Figure A2: Beta mixture ---  ≥  μ
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

x_grid = np.linspace(1e-4, 1 - 1e-4, 500)

for idx, k in enumerate([1, 2, 3]):
    ax = axes[idx]
    res = results_mix[k]
    means_k = res["alphas"] / (res["alphas"] + res["betas"])

    # Data histogram
    ax.hist(pc, bins=50, density=True, alpha=0.35, color="steelblue",
            edgecolor="white", label="Data")

    # Component densities
    comp_colors = ["#e74c3c", "#2ecc71", "#f39c12"]
    mixture_density = np.zeros_like(x_grid)
    for j in range(k):
        from scipy.stats import beta as beta_dist

        comp_density = res["pi"][j] * beta_dist.pdf(
            x_grid, res["alphas"][j], res["betas"][j]
        )
        mixture_density += comp_density
        ax.plot(x_grid, comp_density, color=comp_colors[j],
                linewidth=1.5, linestyle="--", alpha=0.8,
                label=f"K{j + 1}: π={res['pi'][j]:.2f}, μ={means_k[j]:.2f}")

    ax.plot(x_grid, mixture_density, color="black",
            linewidth=2, label="Mixture")

    bic_str = f"BIC={res['bic']:.0f}"
    marker = " <- best" if k == best_k else ""
    ax.set_title(f"K={k} components  {bic_str}{marker}", fontsize=11)
    ax.set_xlabel("Protein confidence", fontsize=10)
    ax.set_ylabel("Density" if idx == 0 else "", fontsize=10)
    ax.legend(fontsize=8)
    ax.axvline(0.2, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(0.8, color="gray", linestyle=":", alpha=0.5)

plt.suptitle(
    "Beta mixture model on gene-level protein confidence\n"
    f"(n={len(pc):,} genes with ≥5 high-RNA observations)",
    fontsize=12, y=1.02,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A2_beta_mixture.png", dpi=300, bbox_inches="tight")
plt.close()

# ===================================================================
# ANALYSIS 3: Molecular portrait + weighted logistic regression
# ===================================================================
section("Analysis 3: Molecular portrait of concordant vs suppressed genes")

# Gene-level feature matrix: one row per gene
gene_feat = (
    df.groupby("ensembl_id")[FEATURES + ["gene_class", "gene_symbol"]]
    .first()
    .reset_index()
)
gene_feat = gene_feat.merge(
    atlas[["ensembl_id", "protein_confidence", "suppression_rate"]],
    on="ensembl_id", how="left",
)

conc = gene_feat[gene_feat["gene_class"] == "consistently_concordant"]
supp = gene_feat[gene_feat["gene_class"] == "consistently_suppressed"]
print(f"Concordant genes: {len(conc):,}  |  Suppressed genes: {len(supp):,}")

# 3a. Feature-by-feature comparison with Cohen's d and Mann-Whitney
portrait_rows = []
pvals = []
feat_labels = []

for feat in FEATURES:
    a = conc[feat].dropna().values
    b = supp[feat].dropna().values
    if len(a) < 30 or len(b) < 30:
        continue
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    d = cohens_d(a, b)  # positive = concordant > suppressed
    portrait_rows.append({
        "feature": feat,
        "label": FEATURE_LABELS.get(feat, feat),
        "mean_concordant": np.mean(a),
        "mean_suppressed": np.mean(b),
        "median_concordant": np.median(a),
        "median_suppressed": np.median(b),
        "cohens_d": d,
        "p_value": p,
        "n_concordant": len(a),
        "n_suppressed": len(b),
    })
    pvals.append(p)
    feat_labels.append(feat)

portrait_df = pd.DataFrame(portrait_rows)
portrait_df["p_fdr"] = fdr_bh(portrait_df["p_value"].values)
portrait_df["significant"] = portrait_df["p_fdr"] < 0.05
portrait_df = portrait_df.sort_values("cohens_d", ascending=False)

print(f"\nTop 10 features where concordant > suppressed (Cohen's d):")
print(portrait_df.head(10)[["label", "cohens_d", "mean_concordant",
                            "mean_suppressed", "p_fdr"]].to_string(index=False))
print(f"\nTop 10 features where suppressed > concordant (Cohen's d):")
print(portrait_df.tail(10)[["label", "cohens_d", "mean_concordant",
                            "mean_suppressed", "p_fdr"]].to_string(index=False))

portrait_df.to_csv(OUT_DIR / "A3_feature_portrait.csv", index=False)

# 3b. Weighted logistic regression on extreme populations (seems liek a more accurate approach)
#     Use mixture model posteriors as weights if available, else equal weights
lr_genes = gene_feat[
    gene_feat["gene_class"].isin(["consistently_concordant", "consistently_suppressed"])
].copy()
lr_genes["y"] = (lr_genes["gene_class"] == "consistently_concordant").astype(int)


if best_k > 1 and "p_concordant_mixture" in post_df.columns:
    lr_genes = lr_genes.merge(
        post_df[["ensembl_id", "p_concordant_mixture", "p_suppressed_mixture"]],
        on="ensembl_id", how="left",
    )
    lr_genes["weight"] = np.where(
        lr_genes["y"] == 1,
        lr_genes["p_concordant_mixture"].fillna(1.0),
        lr_genes["p_suppressed_mixture"].fillna(1.0),
    )
else:
    lr_genes["weight"] = 1.0

# Use top-15 features by |Cohen's d| for interpretability
top_feats_lr = (
    portrait_df.reindex(portrait_df["cohens_d"].abs().sort_values(ascending=False).index)
    .head(15)["feature"]
    .tolist()
)
top_feats_lr = [f for f in top_feats_lr if f in lr_genes.columns]

X_lr = lr_genes[top_feats_lr].fillna(lr_genes[top_feats_lr].median())
y_lr = lr_genes["y"].values
w_lr = lr_genes["weight"].values

scaler = StandardScaler()
X_lr_scaled = scaler.fit_transform(X_lr)

lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
lr.fit(X_lr_scaled, y_lr, sample_weight=w_lr)

lr_auc = roc_auc_score(y_lr, lr.predict_proba(X_lr_scaled)[:, 1])
_cv_aucs = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr, te in skf.split(lr_genes, y_lr):
    tr_df = lr_genes.iloc[tr]
    a_tr, b_tr = tr_df[tr_df["y"] == 1], tr_df[tr_df["y"] == 0]
    d_tr = {f: abs(cohens_d(a_tr[f].dropna().values, b_tr[f].dropna().values))
            for f in FEATURES
            if a_tr[f].notna().sum() > 10 and b_tr[f].notna().sum() > 10}
    sel = [f for f, _ in sorted(d_tr.items(), key=lambda kv: -kv[1])[:15]]
    Xtr = tr_df[sel].fillna(tr_df[sel].median())
    Xte = lr_genes.iloc[te][sel].fillna(tr_df[sel].median())
    sc_f = StandardScaler().fit(Xtr)
    lr_f = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(
        sc_f.transform(Xtr), y_lr[tr])
    _cv_aucs.append(roc_auc_score(y_lr[te], lr_f.predict_proba(sc_f.transform(Xte))[:, 1]))
print(f"Logistic CV AUC (feature selection in-fold): "
      f"{np.mean(_cv_aucs):.4f} +/- {np.std(_cv_aucs):.4f}  (in-sample was {lr_auc:.4f})")
print(f"\nWeighted logistic regression AUC (concordant vs suppressed): {lr_auc:.4f}")
print("(This is the interpretable translational fate equation)")

coef_df = pd.DataFrame({
    "feature": top_feats_lr,
    "label": [FEATURE_LABELS.get(f, f) for f in top_feats_lr],
    "coefficient": lr.coef_[0],
    "odds_ratio": np.exp(lr.coef_[0]),
}).sort_values("coefficient", ascending=False)

print("\nLogistic regression coefficients (positive = favours concordant):")
print(coef_df[["label", "coefficient", "odds_ratio"]].to_string(index=False))

coef_df.to_csv(OUT_DIR / "A3_logistic_coefficients.csv", index=False)


# To support a bit about linear (additive) vs interaction-based ML approach = same difference
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

gbm_X = X_lr
gbm_y = y_lr
gbm_groups = lr_genes["ensembl_id"].values

gkf = GroupKFold(n_splits=5)
gbm_aucs = []
for tr, te in gkf.split(gbm_X, gbm_y, groups=gbm_groups):
    clf = HistGradientBoostingClassifier(**TUNED_PARAMS)
    clf.fit(gbm_X.iloc[tr], gbm_y[tr])
    gbm_aucs.append(roc_auc_score(gbm_y[te], clf.predict_proba(gbm_X.iloc[te])[:, 1]))

print(f"\n--- Same-task linear vs non-linear (extremes only, 15 features) ---")
print(f"Logistic (linear):  CV AUC = {np.mean(_cv_aucs):.4f} +/- {np.std(_cv_aucs):.4f}")
print(f"GBM (non-linear):   CV AUC = {np.mean(gbm_aucs):.4f} +/- {np.std(gbm_aucs):.4f}")
print(f"Delta (GBM - linear):  {np.mean(gbm_aucs) - np.mean(_cv_aucs):+.4f}")


# To tighten the above with the same folds - more appropriate. Result is the same though.
def select_top15(train_df):
    a = train_df[train_df["y"] == 1]
    b = train_df[train_df["y"] == 0]
    d = {f: abs(cohens_d(a[f].dropna().values, b[f].dropna().values))
         for f in FEATURES
         if a[f].notna().sum() > 10 and b[f].notna().sum() > 10}
    return [f for f, _ in sorted(d.items(), key=lambda kv: -kv[1])[:15]]

gkf = GroupKFold(n_splits=5)
groups = lr_genes["ensembl_id"].values

# --- Logistic (linear) ---
_cv_aucs = []
for tr, te in gkf.split(lr_genes, y_lr, groups=groups):
    tr_df = lr_genes.iloc[tr]
    sel = select_top15(tr_df)
    med = tr_df[sel].median()
    Xtr = tr_df[sel].fillna(med)
    Xte = lr_genes.iloc[te][sel].fillna(med)
    sc_f = StandardScaler().fit(Xtr)
    lr_f = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(
        sc_f.transform(Xtr), y_lr[tr])
    _cv_aucs.append(roc_auc_score(y_lr[te], lr_f.predict_proba(sc_f.transform(Xte))[:, 1]))

# --- GBM (non-linear), same folds + same in-fold selection ---
gbm_aucs = []
for tr, te in gkf.split(lr_genes, y_lr, groups=groups):
    tr_df = lr_genes.iloc[tr]
    sel = select_top15(tr_df)
    med = tr_df[sel].median()
    Xtr = tr_df[sel].fillna(med)
    Xte = lr_genes.iloc[te][sel].fillna(med)
    clf = HistGradientBoostingClassifier(**TUNED_PARAMS)
    clf.fit(Xtr, y_lr[tr])
    gbm_aucs.append(roc_auc_score(y_lr[te], clf.predict_proba(Xte)[:, 1]))

print(f"\n--- Same-task linear vs non-linear (extremes only, 15 features) ---")
print(f"Logistic (linear):    CV AUC = {np.mean(_cv_aucs):.4f} +/- {np.std(_cv_aucs):.4f}")
print(f"GBM (non-linear):     CV AUC = {np.mean(gbm_aucs):.4f} +/- {np.std(gbm_aucs):.4f}")
print(f"Delta (GBM - linear): {np.mean(gbm_aucs) - np.mean(_cv_aucs):+.4f}")

# --- Figure A3a: Cohen's d portrait (top 20 by |d|) ---
top20 = portrait_df.reindex(
    portrait_df["cohens_d"].abs().sort_values(ascending=False).index
).head(20).sort_values("cohens_d")

fig, ax = plt.subplots(figsize=(9, 7))
colors_d = ["#e74c3c" if d < 0 else "#2ecc71" for d in top20["cohens_d"]]
bars = ax.barh(
    top20["label"], top20["cohens_d"],
    color=colors_d, edgecolor="white", linewidth=0.4,
)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Cohen's d  (positive = concordant > suppressed)", fontsize=10)
ax.set_title(
    "Molecular portrait: features distinguishing concordant from suppressed genes\n"
    "(top 20 by |Cohen's d|, FDR < 0.05)",
    fontsize=11,
)
ax.tick_params(axis="y", labelsize=9)

# Annotate FDR significance
for bar, (_, row) in zip(bars, top20.iterrows()):
    sig = "***" if row["p_fdr"] < 0.001 else "**" if row["p_fdr"] < 0.01 \
        else "*" if row["p_fdr"] < 0.05 else ""
    if sig:
        xpos = bar.get_width()
        ax.text(xpos + 0.01 * np.sign(xpos), bar.get_y() + bar.get_height() / 2,
                sig, va="center", ha="left" if xpos > 0 else "right", fontsize=8)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A3_portrait_cohens_d.png", dpi=300, bbox_inches="tight")
plt.close()

# --- Figure A3b: Logistic regression coefficients ---
fig, ax = plt.subplots(figsize=(8, 6))
coef_plot = coef_df.sort_values("coefficient")
bar_cols = ["#e74c3c" if c < 0 else "#2ecc71" for c in coef_plot["coefficient"]]
ax.barh(coef_plot["label"], coef_plot["coefficient"],
        color=bar_cols, edgecolor="white", linewidth=0.4)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Logistic regression coefficient\n(positive = favours concordant translation)", fontsize=10)
ax.set_title(
    f"Translational fate equation (AUC = {lr_auc:.3f})\n"
    "Interpretable logistic model on extreme gene populations",
    fontsize=11,
)
ax.tick_params(axis="y", labelsize=9)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A3_logistic_coefs.png", dpi=300, bbox_inches="tight")
plt.close()

# Later addition to account for collinearity which is indeed present in this dataset
# Decorrelated feature set: one representative per biological axis, chosen to
# avoid the within-block collinearity (RBP family, uORF family) that produces
# unstable/sign-flipped coefficients. This makes the logistic an interpretable
# additive model rather than a partialled mess.
REPRESENTATIVE_FEATS = [
    "rbp_n_binding_rbps",   # RBP occupancy (stands in for HuR/Pumilio/hnRNP/density)
    "has_uorf",             # uORF architecture (stands in for length/count/PhastCons)
    "is_nuclear",           # subcellular localisation
    "complex_size_max",     # complex membership / dosage balance
    "Transcript count",     # isoform complexity
    "is_secreted",          # secretory liability (strongest negative)
    "nterm_hydro_mean_1_25",# membrane/secretory hydrophobicity
    "cai",                  # codon adaptation
]
feats_lr = [f for f in REPRESENTATIVE_FEATS if f in lr_genes.columns]

# Sanity check: report the within-set correlation so collinearity is documented
X_raw = lr_genes[feats_lr].fillna(lr_genes[feats_lr].median())
corr_max = (X_raw.corr().abs().values[np.triu_indices(len(feats_lr), k=1)]).max()
print(f"\nReduced feature set: {len(feats_lr)} features, "
      f"max pairwise |r| = {corr_max:.2f}")

X_lr = X_raw
y_lr = lr_genes["y"].values

scaler = StandardScaler()
X_lr_scaled = scaler.fit_transform(X_lr)

# Cross-validated AUC (in-fold, no feature selection to leak since set is fixed)
from sklearn.model_selection import StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_aucs = []
for tr, te in cv.split(X_lr_scaled, y_lr):
    m = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(
        X_lr_scaled[tr], y_lr[tr])
    cv_aucs.append(roc_auc_score(y_lr[te], m.predict_proba(X_lr_scaled[te])[:, 1]))

lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
lr.fit(X_lr_scaled, y_lr)
lr_auc = roc_auc_score(y_lr, lr.predict_proba(X_lr_scaled)[:, 1])
print(f"\nLogistic regression (decorrelated, {len(feats_lr)} features):")
print(f"CV AUC = {np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f}  "
      f"(in-sample {lr_auc:.4f})")
print("(Interpretable additive translatability model)")

coef_df_interpret = pd.DataFrame({
    "feature": feats_lr,
    "label": [FEATURE_LABELS.get(f, f) for f in feats_lr],
    "coefficient": lr.coef_[0],
    "odds_ratio": np.exp(lr.coef_[0]),
}).sort_values("coefficient", ascending=False)

print("\nLogistic regression coefficients (decorrelated):")
print(coef_df_interpret[["label", "coefficient", "odds_ratio"]].to_string(index=False))

# ===================================================================
# ANALYSIS 4: Tissue concordance characterisation
# ===================================================================
section("Analysis 4: Tissue concordance characterisation")

tissue_conc_rows = []

for (tissue, cell_type), grp in df.groupby(["ts_tissue", "ts_cell_type"]):
    if len(grp) < 100:
        continue
    r, p = spearmanr(grp["rna_rank"], grp["protein_score"])
    n_total = len(grp)
    frac_supp = (grp["discord_cat"] == "suppressed").sum() / n_total \
        if "discord_cat" in grp.columns else np.nan
    frac_conc = (grp["discord_cat"].isin(
        ["concordant_pos", "concordant_neg"])).sum() / n_total \
        if "discord_cat" in grp.columns else np.nan
    detect_rate = grp["y_bin"].mean()

    tissue_conc_rows.append({
        "tissue": tissue,
        "cell_type": cell_type,
        "rho": r,
        "p": p,
        "n": n_total,
        "frac_suppressed": frac_supp,
        "frac_concordant": frac_conc,
        "detection_rate": detect_rate,
        "is_brain": int(tissue in ["Caudate", "Cerebellum",
                                   "Cerebral cortex", "Hippocampus"]),
    })

conc_df = pd.DataFrame(tissue_conc_rows)
conc_df.to_csv(OUT_DIR / "A4_tissue_concordance.csv", index=False)

print(f"Tissue x cell type strata: {len(conc_df)}")
print(f"\nSpearman rho range: [{conc_df['rho'].min():.3f}, {conc_df['rho'].max():.3f}]")
print(f"Mean rho: {conc_df['rho'].mean():.3f} +/- {conc_df['rho'].std():.3f}")
print(f"\nTop 5 highest concordance tissue x cell types:")
print(conc_df.nlargest(5, "rho")[["tissue", "cell_type", "rho", "n"]].to_string(index=False))
print(f"\nBottom 5 lowest concordance tissue x cell types:")
print(conc_df.nsmallest(5, "rho")[["tissue", "cell_type", "rho", "n"]].to_string(index=False))

# Pivot for heatmap: tissue x cell type
pivot_conc = conc_df.pivot_table(
    index="tissue", columns="cell_type", values="rho", aggfunc="mean"
)
# Sort tissues by mean rho
pivot_conc = pivot_conc.loc[
    pivot_conc.mean(axis=1).sort_values(ascending=False).index
]

# --- Figure A4: Tissue concordance heatmap ---
fig, axes = plt.subplots(1, 2, figsize=(16, 8),
                         gridspec_kw={"width_ratios": [2, 1]})

# Left: tissue x cell_type heatmap
ax = axes[0]
sns.heatmap(
    pivot_conc,
    cmap="RdYlGn", center=0.3, vmin=0.0, vmax=0.7,
    ax=ax, linewidths=0.3, linecolor="white",
    cbar_kws={"label": "Spearman ρ", "shrink": 0.6},
    annot=True, fmt=".2f", annot_kws={"size": 7},
)
ax.set_title("RNA–protein concordance by tissue x cell type\n"
             "(Spearman rho: RNA rank vs protein score)", fontsize=11)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

# Right: tissue-level mean rho + detection rate
ax = axes[1]
tissue_summary = (
    conc_df.groupby("tissue")
    .agg(mean_rho=("rho", "mean"), mean_det=("detection_rate", "mean"))
    .sort_values("mean_rho", ascending=True)
)
colors_t = ["#c0392b" if r < 0.25 else "#e67e22" if r < 0.35
else "#27ae60" for r in tissue_summary["mean_rho"]]
ax.barh(tissue_summary.index, tissue_summary["mean_rho"],
        color=colors_t, edgecolor="white", linewidth=0.3)
ax.axvline(r_global, color="black", linestyle="--", linewidth=1.2,
           label=f"Global ρ = {r_global:.3f}", alpha=0.7)
ax.set_xlabel("Mean Spearman ρ", fontsize=10)
ax.set_title("Tissue-level RNA–protein concordance", fontsize=11)
ax.legend(fontsize=9)
ax.tick_params(axis="y", labelsize=8)

plt.suptitle(
    "Translation fidelity varies across human tissues and cell types",
    fontsize=12, y=1.01,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A4_tissue_concordance.png", dpi=200, bbox_inches="tight")
plt.close()

# ===================================================================
# ANALYSIS 3b: Molecular portrait stability across tissues
# ===================================================================
section("Analysis 3b: Portrait stability top-3 vs bottom-3 concordance tissues")

# Get tissue ranking from A4 results
tissue_rho_summary = (
    conc_df.groupby("tissue")["rho"]
    .mean()
    .sort_values(ascending=False)
)
top3_tissues = tissue_rho_summary.head(3).index.tolist()
bot3_tissues = tissue_rho_summary.tail(3).index.tolist()
tissues_6 = top3_tissues + bot3_tissues

print(f"Top-3 concordance tissues:    {top3_tissues}")
print(f"Bottom-3 concordance tissues: {bot3_tissues}")

# For each tissue computing Cohen's d (concordant vs suppressed)
tissue_portrait = {}

for tissue in tissues_6:
    # Genes observed in this tissue
    tissue_genes = set(df[df["ts_tissue"] == tissue]["ensembl_id"].unique())

    # Filter gene_feat to those genes, keep only extreme classes
    gf_t = gene_feat[
        (gene_feat["ensembl_id"].isin(tissue_genes)) &
        (gene_feat["gene_class"].isin(
            ["consistently_concordant", "consistently_suppressed"]
        ))
    ]

    conc_t = gf_t[gf_t["gene_class"] == "consistently_concordant"]
    supp_t = gf_t[gf_t["gene_class"] == "consistently_suppressed"]

    if len(conc_t) < 20 or len(supp_t) < 10:
        print(f"  [skip] {tissue}: concordant={len(conc_t)}, "
              f"suppressed={len(supp_t)} too few genes")
        continue

    d_vals = {}
    for feat in FEATURES:
        a = conc_t[feat].dropna().values
        b = supp_t[feat].dropna().values
        if len(a) < 10 or len(b) < 5:
            continue
        d_vals[feat] = cohens_d(a, b)

    tissue_portrait[tissue] = d_vals
    print(f"  {tissue:<20s}  concordant={len(conc_t):,}  "
          f"suppressed={len(supp_t):,}  features={len(d_vals)}")


portrait_tissue_df = pd.DataFrame(tissue_portrait)

# Keep only features present in all 6 tissues and in global portrait
common_feats = (
    portrait_tissue_df.dropna(how="any").index
    .intersection(portrait_df["feature"].values)
)
portrait_tissue_df = portrait_tissue_df.loc[common_feats]

global_d = portrait_df.set_index("feature")["cohens_d"]
portrait_tissue_df["global_d"] = global_d.reindex(portrait_tissue_df.index)
portrait_tissue_df = portrait_tissue_df.sort_values("global_d", ascending=False)
portrait_tissue_df = portrait_tissue_df.drop(columns=["global_d"])

portrait_tissue_df.index = [
    FEATURE_LABELS.get(f, f) for f in portrait_tissue_df.index
]

# Rename columns: tissue + rho annotation (up = top-3 concordance, down = bottom-3)
col_labels = {}
for t in portrait_tissue_df.columns:
    rho = tissue_rho_summary.get(t, np.nan)
    tier = "up" if t in top3_tissues else "down"
    col_labels[t] = f"{tier} {t}\n(ρ={rho:.2f})"
portrait_tissue_df = portrait_tissue_df.rename(columns=col_labels)

# Compute stability: std of Cohen's d across the 6 tissues per feature
portrait_tissue_df["std_across_tissues"] = portrait_tissue_df.std(axis=1)
most_stable = portrait_tissue_df["std_across_tissues"].nsmallest(5).index.tolist()
most_variable = portrait_tissue_df["std_across_tissues"].nlargest(5).index.tolist()

print(f"\nMost stable features across tissues (low std of d):")
for f in most_stable:
    print(f"{f:<35s}  std={portrait_tissue_df.loc[f,'std_across_tissues']:.3f}")
print(f"\nMost tissue-variable features:")
for f in most_variable:
    print(f"{f:<35s}  std={portrait_tissue_df.loc[f,'std_across_tissues']:.3f}")

portrait_tissue_df_plot = portrait_tissue_df.drop(columns=["std_across_tissues"])

# Also compute Spearman correlation of portraits between all tissue pairs
from scipy.stats import spearmanr as sp_r
tissues_avail = list(portrait_tissue_df_plot.columns)
portrait_corr = pd.DataFrame(
    index=tissues_avail, columns=tissues_avail, dtype=float
)
for t1 in tissues_avail:
    for t2 in tissues_avail:
        r, _ = sp_r(
            portrait_tissue_df_plot[t1].values,
            portrait_tissue_df_plot[t2].values,
        )
        portrait_corr.loc[t1, t2] = r

print(f"\nPortrait correlation matrix (Spearman rho between tissue portraits):")
print(portrait_corr.round(3).to_string())
mean_off_diag = portrait_corr.values[
    ~np.eye(len(portrait_corr), dtype=bool)
].mean()
print(f"\nMean off-diagonal rho: {mean_off_diag:.3f}")
if mean_off_diag > 0.7:
    print("-> Portrait is highly stable across tissues - "
          "translatability is gene-intrinsic")
elif mean_off_diag > 0.4:
    print("-> Portrait is moderately stable - "
          "core features conserved, some tissue-specific variation")
else:
    print("-> Portrait shifts substantially across tissues - "
          "tissue-specific regulation dominates")

# --- Figure A3c: Portrait stability heatmap ---
fig, axes = plt.subplots(1, 2, figsize=(18, 8),
                          gridspec_kw={"width_ratios": [3, 1]})

ax = axes[0]
# Separate top-3 and bottom-3 columns visually
top3_cols = [c for c in portrait_tissue_df_plot.columns if "▲" in c]
bot3_cols = [c for c in portrait_tissue_df_plot.columns if "▼" in c]
ordered_cols = top3_cols + bot3_cols

sns.heatmap(
    portrait_tissue_df_plot[ordered_cols],
    cmap="RdBu_r", center=0, vmin=-1.5, vmax=1.5,
    ax=ax, linewidths=0.3, linecolor="white",
    cbar_kws={"label": "Cohen's d (concordant − suppressed)", "shrink": 0.6},
    annot=True, fmt=".2f", annot_kws={"size": 7},
)
# Vertical separator between top-3 and bottom-3
ax.axvline(len(top3_cols), color="black", linewidth=2, linestyle="--",
           alpha=0.6)
ax.text(len(top3_cols) / 2, -0.7, "High concordance tissues",
        ha="center", fontsize=9, color="darkblue",
        transform=ax.get_xaxis_transform())
ax.text(len(top3_cols) + len(bot3_cols) / 2, -0.7,
        "Low concordance tissues",
        ha="center", fontsize=9, color="darkred",
        transform=ax.get_xaxis_transform())
ax.set_title(
    "Molecular portrait stability across tissues\n"
    "Cohen's d: concordant vs suppressed genes  "
    "(▲ = high concordance, ▼ = low concordance)",
    fontsize=11,
)
ax.set_xlabel("")
ax.set_ylabel("Feature", fontsize=10)
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

# Right: portrait correlation heatmap
ax = axes[1]
sns.heatmap(
    portrait_corr.astype(float)[ordered_cols].loc[ordered_cols],
    cmap="RdYlGn", vmin=0, vmax=1, center=0.5,
    ax=ax, linewidths=0.3,
    cbar_kws={"label": "Spearman ρ between portraits", "shrink": 0.6},
    annot=True, fmt=".2f", annot_kws={"size": 8},
)
ax.axvline(len(top3_cols), color="black", linewidth=2, linestyle="--",
           alpha=0.6)
ax.axhline(len(top3_cols), color="black", linewidth=2, linestyle="--",
           alpha=0.6)
ax.set_title(
    f"Portrait similarity between tissues\n"
    f"(mean off-diagonal ρ = {mean_off_diag:.3f})",
    fontsize=11,
)
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=7)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)

plt.suptitle(
    "Molecular portrait of translatability: stable vs tissue-variable features",
    fontsize=12, y=1.01,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_A3c_portrait_stability.png",
            dpi=300, bbox_inches="tight")
plt.close()
print("Saved: fig_A3c_portrait_stability.png")


# ===================================================================
# ANALYSIS 5: Unexplained suppression residual as discovery
# ===================================================================
section("Analysis 5: Unexplained suppression, residual analysis")

# Get consistently suppressed genes with OOF residuals
if scores is not None:
    score_data = scores.copy()
else:
    score_data = df[["ensembl_id", "gene_symbol", "ts_tissue",
                     "rna_rank", "protein_score", "y_bin",
                     "p_detected_oof", "discordance_residual",
                     "discord_cat"]].copy() \
        if "discordance_residual" in df.columns else None

if score_data is None:
    print("WARNING: residual data not available skipping A5")
else:
    # Merge gene class
    score_data = score_data.merge(
        atlas[["ensembl_id", "gene_class", "protein_confidence",
               "suppression_rate"]],
        on="ensembl_id", how="left",
    )

    supp_obs = score_data[score_data["discord_cat"] == "suppressed"].copy()
    print(f"Suppressed observations: {len(supp_obs):,}")
    print(f"Suppressed genes: {supp_obs['ensembl_id'].nunique():,}")

    gene_supp = supp_obs.groupby(["ensembl_id", "gene_symbol"]).agg(
        mean_residual=("discordance_residual", "mean"),
        std_residual=("discordance_residual", "std"),
        n_obs=("discordance_residual", "count"),
        mean_rna_rank=("rna_rank", "mean"),
        mean_p_detected=("p_detected_oof", "mean"),
    ).reset_index()

    # Merge sequence features for regression
    gene_feat_supp = gene_feat[
        gene_feat["ensembl_id"].isin(gene_supp["ensembl_id"])
    ].copy()
    gene_supp = gene_supp.merge(
        gene_feat_supp[["ensembl_id"] + FEATURES],
        on="ensembl_id", how="left",
    )

    feat_supp_avail = [f for f in FEATURES
                       if f in gene_supp.columns
                       and gene_supp[f].notna().mean() > 0.7]
    X_supp = gene_supp[feat_supp_avail].fillna(
        gene_supp[feat_supp_avail].median()
    )
    y_supp = gene_supp["mean_residual"].fillna(0)

    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import cross_val_score

    gbr = HistGradientBoostingRegressor(**TUNED_PARAMS)
    cv_r2 = cross_val_score(
        gbr, X_supp, y_supp, cv=5, scoring="r2"
    )
    print(f"\nVariance in suppression residual explained by sequence features:")
    print(f"5-fold CV R^2 = {cv_r2.mean():.4f} +/- {cv_r2.std():.4f}")
    print(f"Unexplained fraction: {max(0, 1 - cv_r2.mean()):.1%}")

    # Fit on all data for ranking
    gbr.fit(X_supp, y_supp)
    gene_supp["residual_predicted_by_seq"] = gbr.predict(X_supp)
    gene_supp["residual_unexplained"] = (
            gene_supp["mean_residual"] - gene_supp["residual_predicted_by_seq"]
    )

    # Rank by most unexplained (most negative residual unexplained)
    gene_supp_ranked = gene_supp[gene_supp["n_obs"] >= 3].sort_values(
        "residual_unexplained"
    )

    print(f"\nTop 20 most unexplainably suppressed genes:")
    print(f"(High RNA predicted -> high P(detected) -> but protein absent;"
          f"NOT explained by any of {len(feat_supp_avail)} sequence features)")
    print()
    cols_show = ["gene_symbol", "mean_residual", "mean_p_detected",
                 "mean_rna_rank", "residual_unexplained", "n_obs"]
    print(gene_supp_ranked.head(20)[cols_show].to_string(index=False))

    gene_supp_ranked.to_csv(
        OUT_DIR / "A5_unexplained_suppression.csv", index=False
    )

    # --- Figure A5: Unexplained suppression ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: Actual vs sequence-predicted residual
    # R²
    ax = axes[0]
    ax.scatter(
        gene_supp["residual_predicted_by_seq"],
        gene_supp["mean_residual"],
        alpha=0.3, s=15, color="steelblue", edgecolors="none",
    )
    lims = [
        min(gene_supp["residual_predicted_by_seq"].min(),
            gene_supp["mean_residual"].min()) - 0.05,
        max(gene_supp["residual_predicted_by_seq"].max(),
            gene_supp["mean_residual"].max()) + 0.05,
    ]
    ax.plot(lims, lims, "k--", alpha=0.4, linewidth=1)
    ax.set_xlabel("Sequence-predicted residual", fontsize=10)
    ax.set_ylabel("Actual mean residual (suppressed obs)", fontsize=10)
    ax.set_title(
        f"Suppression residual: sequence-explained vs actual\n"
        f"CV R² = {cv_r2.mean():.3f}  "
        f"(unexplained: {max(0, 1 - cv_r2.mean()):.1%})",
        fontsize=11,
    )
    # Highlight most unexplained genes
    top_unexpl = gene_supp_ranked.head(10)
    ax.scatter(
        top_unexpl["residual_predicted_by_seq"],
        top_unexpl["mean_residual"],
        color="#e74c3c", s=40, zorder=5, label="Most unexplained",
    )
    for _, row in top_unexpl.head(5).iterrows():
        ax.annotate(
            row["gene_symbol"],
            (row["residual_predicted_by_seq"], row["mean_residual"]),
            fontsize=7, xytext=(5, 3), textcoords="offset points",
            color="#c0392b",
        )
    ax.legend(fontsize=9)

    # Panel 2: Distribution of unexplained residual
    ax = axes[1]
    ax.hist(
        gene_supp["residual_unexplained"].dropna(),
        bins=50, color="steelblue", edgecolor="white", alpha=0.8,
    )
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    # Mark most unexplained threshold
    thresh = gene_supp_ranked["residual_unexplained"].quantile(0.05)
    ax.axvline(thresh, color="#e74c3c", linewidth=1.5, linestyle="--",
               label=f"Bottom 5% (< {thresh:.2f})")
    ax.set_xlabel("Unexplained suppression residual", fontsize=10)
    ax.set_ylabel("Number of genes", fontsize=10)
    ax.set_title(
        "Distribution of sequence-unexplained suppression\n"
        "(genes left of 0 are more suppressed than sequence predicts)",
        fontsize=11,
    )
    ax.legend(fontsize=9)

    plt.suptitle(
        "Sequence-unexplained suppression: candidate novel post-transcriptional regulatees",
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_A5_unexplained_suppression.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: fig_A5_unexplained_suppression.png")

# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")

print("=" * 60)
print("Analysis 1: Spearman r decomposition")
print(f"Global r = {r_global:.4f} (n = {len(df):,} observations)")
for gc in CLASS_ORDER:
    if gc in class_rho:
        print(f"{CLASS_LABELS[gc]:<15s}  rho = {class_rho[gc]['rho']:+.4f}")
print(f"Tissue range: [{tissue_rho_df['rho'].min():.3f}, "
      f"{tissue_rho_df['rho'].max():.3f}]")

print("\nAnalysis 2: Beta mixture model")
print(f"Best model: K={best_k} (delta BIC vs K=1: "
      f"{results_mix[1]['bic'] - results_mix[best_k]['bic']:.1f})")
best_means = results_mix[best_k]["alphas"] / (
        results_mix[best_k]["alphas"] + results_mix[best_k]["betas"]
)
for j in range(best_k):
    print(f"component {j + 1}: π={results_mix[best_k]['pi'][j]:.3f}  "
          f"mean={best_means[j]:.3f}")

print("\nAnalysis 3: Molecular portrait")
top3 = portrait_df.head(3)
bot3 = portrait_df.tail(3)
print(f"Features most elevated in concordant genes:")
for _, r in top3.iterrows():
    print(f"{r['label']:<30s}  d = {r['cohens_d']:+.3f}")
print(f"  Features most elevated in suppressed genes:")
for _, r in bot3.iterrows():
    print(f"{r['label']:<30s}  d = {r['cohens_d']:+.3f}")
print(f"Logistic regression AUC: {lr_auc:.4f}")
print(f"Top coefficient (concordant): "
      f"{coef_df.iloc[0]['label']} ({coef_df.iloc[0]['coefficient']:+.3f})")
print(f"Top coefficient (suppressed): "
      f"{coef_df.iloc[-1]['label']} ({coef_df.iloc[-1]['coefficient']:+.3f})")

print("\nInterpretable Model")
print(f"Top coefficient (concordant): "
      f"{coef_df_interpret.iloc[0]['label']} ({coef_df_interpret.iloc[0]['coefficient']:+.3f})")
print(f"Top coefficient (suppressed): "
      f"{coef_df_interpret.iloc[-1]['label']} ({coef_df_interpret.iloc[-1]['coefficient']:+.3f})")


print("\nAnalysis 4: Tissue concordance")
print(f"r range across tissue x cell types: "
      f"[{conc_df['rho'].min():.3f}, {conc_df['rho'].max():.3f}]")
print(f"Fold variation: {conc_df['rho'].max() / max(conc_df['rho'].min(), 0.01):.1f}x")
print(f"Highest: {conc_df.nlargest(1, 'rho')[['tissue', 'cell_type', 'rho']].values[0]}")
print(f"Lowest:  {conc_df.nsmallest(1, 'rho')[['tissue', 'cell_type', 'rho']].values[0]}")

if score_data is not None:
    print("\nAnalysis 5: Unexplained suppression")
    print(f"Sequence features explain {max(0, cv_r2.mean()):.1%} of "
          f"suppression residual variance")
    print(f"{max(0, 1 - cv_r2.mean()):.1%} is unexplained - may be "
          f"candidate novel regulatory targets")
    print(f"Top unexplained gene: "
          f"{gene_supp_ranked.iloc[0]['gene_symbol']} "
          f"(residual = {gene_supp_ranked.iloc[0]['mean_residual']:.3f}, "
          f"unexplained = {gene_supp_ranked.iloc[0]['residual_unexplained']:.3f})")
