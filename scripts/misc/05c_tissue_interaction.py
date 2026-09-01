"""
Addition to 05

Extension of misc_analysis

Q: Does tissue context matter only through a main effect, or through a genuine
gene x tissue interaction?

This script adds tissue (or cell type) as a categorical feature and uses
sklearn's `interaction_cst` to decompose its contribution into one of the following:

    - tissue main effect: a per-tissue intercept / calibration shift
     - rna_rank x tissue: tissue modulates the RNA -> protein dose-response
     - gene x tissue: tissue modulates which *gene properties* matter
"""

import json
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

from src.config import ML_DIR, DATA_DIR, RES_DIR
from src.features import ALL_FEATURES_V4
from src.utils import section, build_ladder, summarise_ladder, decompose, run_ladder, within_group_auc, fit_predict, paired_cluster_bootstrap_delta

FIG_DIR = RES_DIR / "figures"
JSON_PATH = ML_DIR / "params.json"

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
N_FOLDS = 5
N_BOOT = 1000
SEED = 42

GROUPING_VARS = ["ts_tissue", "ts_cell_type"]
PRIMARY_GROUP = "ts_tissue"

RUN_PERMUTATION_NULL = True
N_PERM_REPEATS = 5

RUN_POOLED_VS_STRATIFIED = True
RUN_NONBRAIN_SENSITIVITY = True


QUICK_MODE = False
QUICK_N_GENES = 1500

MIN_ROWS_PER_STRATUM = 2000

# _ver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
# if _ver < (1, 2):
#     raise RuntimeError(
#         f"sklearn needs attention"
#     )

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

if QUICK_MODE:
    keep = (pd.Series(df["ensembl_id"].unique())
              .sample(QUICK_N_GENES, random_state=SEED).tolist())
    df = df[df["ensembl_id"].isin(keep)].copy()
    print(f"QUICK_MODE: subsampled to {QUICK_N_GENES} genes ***")

df = df.reset_index(drop=True)
print(f"Shape: {df.shape}")
print(f"Target balance: {df['y_bin'].mean():.1%} detected")
print(f"Genes: {df['ensembl_id'].nunique():,}   "
      f"tissues: {df['ts_tissue'].nunique()}   "
      f"cell types: {df['ts_cell_type'].nunique()}")

FEATURES = [f for f in ALL_FEATURES_V4 if f in df.columns and f != "rna_rank"]
print(f"Gene features: {len(FEATURES)} (+ rna_rank)")


for col in GROUPING_VARS:
    df[col] = df[col].astype("category")

with open(JSON_PATH) as f:
    PARAMS = json.load(f)
for k in ("max_iter", "max_depth", "min_samples_leaf"):
    if k in PARAMS:
        PARAMS[k] = int(PARAMS[k])
PARAMS["random_state"] = SEED
print(f"Params (from params.json, tuned in 05): {PARAMS}")

genes_all = df["ensembl_id"].values
y_all = df["y_bin"].values
gkf = GroupKFold(n_splits=N_FOLDS)

n_fits = len(GROUPING_VARS) * 7 * N_FOLDS
if RUN_PERMUTATION_NULL:
    n_fits += N_PERM_REPEATS * 2 * N_FOLDS
if RUN_NONBRAIN_SENSITIVITY:
    n_fits += 4 * N_FOLDS
print(f"\nPlanned model fits (excluding stratified step): ~{n_fits}")


# ===================================================================
# STEP 1: interaction ladder, per grouping variable
# ===================================================================
ladder_summaries = []
decomp_frames = []
oof_primary = None
fold_assign_primary = None

for group_col in GROUPING_VARS:
    section(f"Step 1: interaction ladder - {group_col}")

    ladder = build_ladder(FEATURES, group_col)
    fold_df, oof, fold_assign = run_ladder(df, ladder, PARAMS, gkf, genes_all)

    summ = summarise_ladder(fold_df)
    summ.insert(0, "group_col", group_col)
    ladder_summaries.append(summ)

    print(f"\n{'model':<24s} {'ROC-AUC':>16s} {'PR-AUC':>16s} {'Brier':>10s}")
    print("-" * 70)
    for _, r in summ.iterrows():
        print(f"{r['model']:<24s} "
              f"{r['roc_auc_mean']:.4f}+/-{r['roc_auc_std']:.4f} "
              f"{r['pr_auc_mean']:.4f}+/-{r['pr_auc_std']:.4f} "
              f"{r['brier_mean']:10.4f}")

    dec = decompose(fold_df, oof, y_all, genes_all, tag=group_col)
    decomp_frames.append(dec)

    print(f"\nDecomposition ({group_col}):")
    for _, r in dec.iterrows():
        print(f"  {r['term']:<22s} dAUC={r['delta_oof']:+.4f}  "
              f"95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
              f"p={r['p_boot']:.3f}  "
              f"(folds: {r['delta_fold_mean']:+.4f}+/-{r['delta_fold_std']:.4f}, "
              f"{r['n_folds_positive']}/{N_FOLDS} positive)")

    if group_col == PRIMARY_GROUP:
        oof_primary = oof
        fold_assign_primary = fold_assign

ladder_df = pd.concat(ladder_summaries, ignore_index=True)
ladder_df.to_csv(ML_DIR / "interaction_ladder.csv", index=False)

decomp_df = pd.concat(decomp_frames, ignore_index=True)
decomp_df.to_csv(ML_DIR / "interaction_decomposition.csv", index=False)


# ===================================================================
# STEP 2: within-gene / within-tissue AUC
# ===================================================================
section("Step 2: within-group discrimination")

wg_rows = []
for name, p in oof_primary.items():
    valid = ~np.isnan(p)
    for scope, grouping in [("within_gene", genes_all),
                            ("within_tissue", df["ts_tissue"].astype(str).values)]:
        res = within_group_auc(y_all[valid], p[valid], grouping[valid])
        res.update({"model": name, "scope": scope,
                    "pooled_auc": roc_auc_score(y_all[valid], p[valid])})
        wg_rows.append(res)

wg_df = pd.DataFrame(wg_rows)
wg_df.to_csv(ML_DIR / "interaction_within_group_auc.csv", index=False)

for scope in ["within_gene", "within_tissue"]:
    sub = wg_df[wg_df["scope"] == scope]
    print(f"\n{scope} (n_groups scored = {sub['n_groups_scored'].iloc[0]:,} "
          f"of {sub['n_groups_total'].iloc[0]:,}):")
    print(f"{'model':<24s} {'pooled':>8s} {'mean':>8s} {'median':>8s} {'weighted':>9s}")
    for _, r in sub.iterrows():
        print(f"{r['model']:<24s} {r['pooled_auc']:8.4f} {r['mean_auc']:8.4f} "
              f"{r['median_auc']:8.4f} {r['weighted_auc']:9.4f}")

# ===================================================================
# STEP 3: pooled vs tissue stratified, scored on identical rows
# ===================================================================
if RUN_POOLED_VS_STRATIFIED:
    section("Step 3: pooled vs stratified (same rows, same folds)")

    p_strat = np.full(len(df), np.nan)
    tissue_vals = df[PRIMARY_GROUP].astype(str).values

    for fold_i, (tr, te) in enumerate(gkf.split(df, groups=genes_all)):
        tr_set = np.zeros(len(df), dtype=bool); tr_set[tr] = True
        te_set = np.zeros(len(df), dtype=bool); te_set[te] = True

        for t in np.unique(tissue_vals):
            in_t = tissue_vals == t
            tr_t = np.where(tr_set & in_t)[0]
            te_t = np.where(te_set & in_t)[0]
            if len(tr_t) < MIN_ROWS_PER_STRATUM or len(te_t) == 0:
                continue
            y_tr_t = df.iloc[tr_t]["y_bin"]
            if y_tr_t.nunique() < 2:
                continue
            cols = list(dict.fromkeys(["rna_rank"] + FEATURES))
            p_strat[te_t] = fit_predict(
                df.iloc[tr_t][cols], y_tr_t, df.iloc[te_t][cols], PARAMS
            )
        print(f"fold {fold_i + 1}/{N_FOLDS} done")

    p_pooled = oof_primary["M1_rna_gene"]
    p_full = oof_primary["M4_free"]

    strat_rows = []
    for t in np.unique(tissue_vals):
        m = (tissue_vals == t) & ~np.isnan(p_strat) & ~np.isnan(p_pooled)
        if m.sum() < 100 or len(np.unique(y_all[m])) < 2:
            continue
        strat_rows.append({
            "tissue": t,
            "n_rows": int(m.sum()),
            "detection_rate": float(y_all[m].mean()),
            "auc_pooled_M1": roc_auc_score(y_all[m], p_pooled[m]),
            "auc_stratified": roc_auc_score(y_all[m], p_strat[m]),
            "auc_M4_free": roc_auc_score(y_all[m], p_full[m]),
        })

    strat_df = pd.DataFrame(strat_rows)
    strat_df["delta_strat_minus_pooled"] = (
        strat_df["auc_stratified"] - strat_df["auc_pooled_M1"])
    strat_df["delta_M4_minus_pooled"] = (
        strat_df["auc_M4_free"] - strat_df["auc_pooled_M1"])
    strat_df = strat_df.sort_values("delta_strat_minus_pooled", ascending=False)
    strat_df.to_csv(ML_DIR / "interaction_pooled_vs_stratified.csv", index=False)

    print(f"\n{'tissue':<20s} {'pooled':>8s} {'strat':>8s} {'M4':>8s} "
          f"{'d(strat)':>9s} {'d(M4)':>9s}")
    for _, r in strat_df.iterrows():
        print(f"{r['tissue']:<20s} {r['auc_pooled_M1']:8.4f} "
              f"{r['auc_stratified']:8.4f} {r['auc_M4_free']:8.4f} "
              f"{r['delta_strat_minus_pooled']:+9.4f} "
              f"{r['delta_M4_minus_pooled']:+9.4f}")
    print(f"\nMean delta (stratified - pooled): "
          f"{strat_df['delta_strat_minus_pooled'].mean():+.4f}")
    print(f"Mean delta (M4 - pooled):         "
          f"{strat_df['delta_M4_minus_pooled'].mean():+.4f}")
else:
    strat_df = None


# ===================================================================
# STEP 4: permutation null for the gene x tissue delta
# ===================================================================
if RUN_PERMUTATION_NULL:
    section("Step 4: label-permutation null")

    ladder_p = build_ladder(FEATURES, PRIMARY_GROUP)
    keep_models = {k: v for k, v in ladder_p.items()
                   if k in ("M3b_rna_x_grp", "M4_free")}

    perm_rows = []
    for rep in range(N_PERM_REPEATS):
        rng = np.random.default_rng(SEED + 1000 + rep)
        df_perm = df.copy()
        df_perm[PRIMARY_GROUP] = pd.Categorical(
            rng.permutation(df[PRIMARY_GROUP].astype(str).values)
        )
        print(f"permutation rep {rep + 1}/{N_PERM_REPEATS}")
        fold_df_p, _, _ = run_ladder(df_perm, keep_models, PARAMS, gkf,
                                     genes_all, oof_store=False, verbose=False)
        wide_p = fold_df_p.pivot(index="fold", columns="model", values="roc_auc")
        d = (wide_p["M4_free"] - wide_p["M3b_rna_x_grp"]).values
        perm_rows.append({"rep": rep, "delta_mean": float(np.mean(d)),
                          "delta_std": float(np.std(d, ddof=1))})
        print(f"null gene x tissue delta = {np.mean(d):+.4f}")

    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(ML_DIR / "interaction_permutation_null.csv", index=False)

    observed = decomp_df[(decomp_df["tag"] == PRIMARY_GROUP)
                         & (decomp_df["term"] == "GENE_x_GROUP")]["delta_oof"].iloc[0]
    null_mean = perm_df["delta_mean"].mean()
    print(f"\nObserved gene x tissue delta: {observed:+.4f}")
    print(f"Permutation null (mean of {N_PERM_REPEATS} reps): {null_mean:+.4f}")
    print(f"Excess over null: {observed - null_mean:+.4f}")
else:
    perm_df = None


# ===================================================================
# STEP 5: sensitivity non-brain only
# ===================================================================
if RUN_NONBRAIN_SENSITIVITY and "is_brain" in df.columns:
    section("Step 5: non-brain sensitivity")

    df_nb = df[df["is_brain"] == 0].reset_index(drop=True)
    df_nb[PRIMARY_GROUP] = df_nb[PRIMARY_GROUP].cat.remove_unused_categories()
    genes_nb = df_nb["ensembl_id"].values
    y_nb = df_nb["y_bin"].values
    print(f"Non-brain rows: {len(df_nb):,}  genes: {df_nb['ensembl_id'].nunique():,}  "
          f"tissues: {df_nb[PRIMARY_GROUP].nunique()}")

    ladder_nb_full = build_ladder(FEATURES, PRIMARY_GROUP)
    ladder_nb = {k: v for k, v in ladder_nb_full.items()
                 if k in ("M1_rna_gene", "M3a_additive", "M3b_rna_x_grp", "M4_free")}

    fold_nb, oof_nb, _ = run_ladder(df_nb, ladder_nb, PARAMS, gkf, genes_nb,
                                    verbose=False)
    summ_nb = summarise_ladder(fold_nb)
    print()
    for _, r in summ_nb.iterrows():
        print(f"  {r['model']:<24s} AUC={r['roc_auc_mean']:.4f}+/-{r['roc_auc_std']:.4f}")

    dec_nb = decompose(fold_nb, oof_nb, y_nb, genes_nb, tag="non_brain")
    print("\nNon-brain decomposition:")
    for _, r in dec_nb.iterrows():
        print(f"  {r['term']:<22s} dAUC={r['delta_oof']:+.4f}  "
              f"95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")

    dec_nb.to_csv(ML_DIR / "interaction_decomposition_nonbrain.csv", index=False)
else:
    dec_nb = None


# ===================================================================
# STEP 6: does the interaction hide antibody quality?
# ===================================================================
if "Reliability" in df.columns:
    section("Step 6: gene x tissue delta stratified by antibody Reliability")

    rel_rows = []
    p_hi = oof_primary["M4_free"]
    p_lo = oof_primary["M3b_rna_x_grp"]
    for rel, idx in df.groupby("Reliability", observed=True).groups.items():
        idx = np.asarray(idx)
        m = idx[~np.isnan(p_hi[idx]) & ~np.isnan(p_lo[idx])]
        if len(m) < 500 or len(np.unique(y_all[m])) < 2:
            continue
        pt, lo, hi, p = paired_cluster_bootstrap_delta(
            y_all[m], p_hi[m], p_lo[m], genes_all[m], n_boot=500
        )
        rel_rows.append({"reliability": rel, "n_rows": len(m),
                         "detection_rate": float(y_all[m].mean()),
                         "auc_M4": roc_auc_score(y_all[m], p_hi[m]),
                         "auc_M3b": roc_auc_score(y_all[m], p_lo[m]),
                         "delta": pt, "ci_lo": lo, "ci_hi": hi, "p_boot": p})

    rel_df = pd.DataFrame(rel_rows)
    rel_df.to_csv(ML_DIR / "interaction_by_reliability.csv", index=False)
    for _, r in rel_df.iterrows():
        print(f"  {r['reliability']:<12s} n={r['n_rows']:>7,}  "
              f"dAUC={r['delta']:+.4f}  95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
else:
    rel_df = None


# ===================================================================
# STEP 7: figures
# ===================================================================
section("Step 7: figures")

# Fig 1: ladder, one panel per grouping variable
fig, axes = plt.subplots(1, len(GROUPING_VARS),
                         figsize=(7 * len(GROUPING_VARS), 5), squeeze=False)
for ax, group_col in zip(axes[0], GROUPING_VARS):
    sub = ladder_df[ladder_df["group_col"] == group_col].copy()
    order = ["M0_rna", "M1_rna_gene", "M2a_rna_grp_additive", "M2b_rna_grp_free",
             "M3a_additive", "M3b_rna_x_grp", "M4_free"]
    sub["model"] = pd.Categorical(sub["model"], categories=order, ordered=True)
    sub = sub.sort_values("model")
    colors = ["#999999", "#4477aa", "#ccbb44", "#ccbb44", "#ee6677", "#ee6677", "#228833"]
    ax.barh(range(len(sub)), sub["roc_auc_mean"], xerr=sub["roc_auc_std"],
            color=colors[:len(sub)], ecolor="gray", capsize=3)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub["model"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.72, sub["roc_auc_mean"].max() + 0.015)
    ax.set_xlabel("ROC-AUC (5-fold gene-grouped CV)")
    ax.set_title(f"Interaction ladder: {group_col}")
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(r["roc_auc_mean"] + r["roc_auc_std"] + 0.0008, i,
                f"{r['roc_auc_mean']:.4f}", va="center", fontsize=8)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_interaction_ladder.png", dpi=300)
plt.close()

# Fig 2: decomposition with bootstrap CIs
fig, ax = plt.subplots(figsize=(9, 5))
plot_terms = ["gene_features_total", "tissue_main_effect", "rna_x_group", "GENE_x_GROUP"]
pos = 0
yticks, ylabels = [], []
for group_col, marker in zip(GROUPING_VARS, ["o", "s"]):
    sub = decomp_df[decomp_df["tag"] == group_col].set_index("term")
    for term in plot_terms:
        if term not in sub.index:
            continue
        r = sub.loc[term]
        ax.errorbar(r["delta_oof"], pos,
                    xerr=[[r["delta_oof"] - r["ci_lo"]], [r["ci_hi"] - r["delta_oof"]]],
                    fmt=marker, color="#228833" if term == "GENE_x_GROUP" else "#4477aa",
                    capsize=4, markersize=6)
        yticks.append(pos); ylabels.append(f"{term} ({group_col})")
        pos += 1
    pos += 0.5
ax.axvline(0, color="black", lw=0.8, ls="--")
ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("delta ROC-AUC (out-of-fold, gene-clustered 95% CI)")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_interaction_decomposition.png", dpi=300)
plt.close()

# Fig 3: within-gene vs pooled AUC
fig, ax = plt.subplots(figsize=(9, 5))
sub = wg_df[wg_df["scope"] == "within_gene"]
x = np.arange(len(sub))
ax.bar(x - 0.2, sub["pooled_auc"], width=0.4, label="pooled AUC", color="#bbbbbb")
ax.bar(x + 0.2, sub["weighted_auc"], width=0.4, label="within-gene AUC (pairs-weighted)",
       color="#228833")
ax.axhline(0.5, color="black", lw=0.8, ls="--")
ax.set_xticks(x); ax.set_xticklabels(sub["model"], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("ROC-AUC")
ax.legend(fontsize=8)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_within_gene_auc.png", dpi=300)
plt.close()

# Fig 4: pooled vs stratified per tissue
if strat_df is not None and len(strat_df):
    fig, ax = plt.subplots(figsize=(9, 6))
    s = strat_df.sort_values("delta_strat_minus_pooled")
    ax.barh(s["tissue"], s["delta_strat_minus_pooled"], color="#ee6677",
            label="stratified - pooled")
    ax.plot(s["delta_M4_minus_pooled"], np.arange(len(s)), "o", color="#228833",
            label="M4 (free) - pooled")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("delta ROC-AUC vs pooled M1 (identical rows)")
    ax.set_title("Per-tissue gain from letting the model be tissue-aware")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_pooled_vs_stratified.png", dpi=300)
    plt.close()

print(f"Figures saved to {FIG_DIR}")


# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")

for group_col in GROUPING_VARS:
    sub = ladder_df[ladder_df["group_col"] == group_col].set_index("model")
    dec = decomp_df[decomp_df["tag"] == group_col].set_index("term")
    print(f"\n--- {group_col} ---")
    for m in ["M0_rna", "M1_rna_gene", "M3a_additive", "M3b_rna_x_grp", "M4_free"]:
        if m in sub.index:
            print(f"{m:<24s} AUC = {sub.loc[m, 'roc_auc_mean']:.4f} "
                  f"+/- {sub.loc[m, 'roc_auc_std']:.4f}")
    if "GENE_x_GROUP" in dec.index:
        r = dec.loc["GENE_x_GROUP"]
        print(f"\nGENE x {group_col.upper()} interaction: "
              f"dAUC = {r['delta_oof']:+.4f}  "
              f"95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  p={r['p_boot']:.3f}")
        print(f"(tissue main effect {dec.loc['tissue_main_effect', 'delta_oof']:+.4f}, "
              f"rna x group {dec.loc['rna_x_group', 'delta_oof']:+.4f})")

wg_gene = wg_df[wg_df["scope"] == "within_gene"].set_index("model")
if "M1_rna_gene" in wg_gene.index and "M4_free" in wg_gene.index:
    print(f"\nWithin-gene AUC: M1 = {wg_gene.loc['M1_rna_gene', 'weighted_auc']:.4f} "
          f"-> M4 = {wg_gene.loc['M4_free', 'weighted_auc']:.4f}")

if perm_df is not None:
    print(f"\nPermutation null for gene x tissue: "
          f"{perm_df['delta_mean'].mean():+.4f} ")
