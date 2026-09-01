"""
Extension on variance decomposition.
"""

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

from src.config import ML_DIR, DATA_DIR, RES_DIR
from src.features import ALL_FEATURES_V4
from src.utils import (section, fit_predict,
                       within_group_auc, add_within_gene_rna, build_ladder, summarise, decompose,
                       run_ladder, partition_ss, partition_null, split_half_reliability, cell_matrix)

FIG_DIR = RES_DIR / "figures"
JSON_PATH = ML_DIR / "params.json"

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
N_FOLDS = 5
N_BOOT = 1000
SEED = 42
GROUP_COL = "ts_tissue"

RUN_LADDER = False              # Part A/B: ladder with new RNA features
RUN_GENE_IDENTITY_BRIDGE = False  # Part D: leaky upper bound
RUN_VARIANCE_DIAGNOSTICS = True  # Part E: reconcile with misc_analysis.py

N_PERM_VARIANCE = 200
N_SPLITHALF = 50
TE_SMOOTHING = 10.0

QUICK_MODE = False
QUICK_N_GENES = 1500

RNA_VARYING = ["rna_rank", "rna_mean_log", "rna_z_in_gene", "rna_rank_in_gene"]
RNA_GENE_CONST = ["rna_gene_mean", "rna_gene_std"]


DECOMPOSITION = [
    ("rna_within_gene_context", "M0_rna_new", "M0_rna_old"),
    ("gene_features_total",     "M1_rna_gene", "M0_rna_new"),
    ("tissue_main_effect",      "M3a_additive", "M1_rna_gene"),
    ("rna_x_group",             "M3b_rna_x_grp", "M3a_additive"),
    ("GENE_x_GROUP",            "M4_free", "M3b_rna_x_grp"),
]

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

if QUICK_MODE:
    keep = (pd.Series(df["ensembl_id"].unique())
            .sample(QUICK_N_GENES, random_state=SEED).tolist())
    df = df[df["ensembl_id"].isin(keep)].copy()
    print(f"*** QUICK_MODE: {QUICK_N_GENES} genes ***")

df = df.reset_index(drop=True)
df = add_within_gene_rna(df)
df[GROUP_COL] = df[GROUP_COL].astype("category")

FEATURES = [f for f in ALL_FEATURES_V4 if f in df.columns and f != "rna_rank"]
GENE_BLOCK = FEATURES + RNA_GENE_CONST

print(f"Shape: {df.shape}   genes: {df['ensembl_id'].nunique():,}")
print(f"RNA block (within-gene varying): {RNA_VARYING}")
print(f"RNA block (gene constant):       {RNA_GENE_CONST}")
print(f"Gene features: {len(GENE_BLOCK)}")
print("\nSanity check on the new features -- variation WITHIN a gene:")
for c in RNA_VARYING:
    within = df.groupby("ensembl_id")[c].std().mean()
    overall = df[c].std()
    print(f"  {c:<18s} mean within-gene SD={within:.4f}   overall SD={overall:.4f}")

with open(JSON_PATH) as f:
    PARAMS = json.load(f)
for k in ("max_iter", "max_depth", "min_samples_leaf"):
    if k in PARAMS:
        PARAMS[k] = int(PARAMS[k])
PARAMS["random_state"] = SEED

genes_all = df["ensembl_id"].values
y_all = df["y_bin"].values


# ===================================================================
# PART A/B: ladder with within-gene RNA context
# ===================================================================
if RUN_LADDER:
    section("Part A: interaction ladder with within-gene RNA context")

    ladder = build_ladder(GENE_BLOCK, GROUP_COL)
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_df, oof = run_ladder(df, ladder, PARAMS, gkf, {"groups": genes_all})

    summ = summarise(fold_df)
    summ.to_csv(ML_DIR / "05d_ladder.csv", index=False)
    print(f"\n{'model':<18s} {'ROC-AUC':>16s} {'Brier':>10s}  label")
    print("-" * 78)
    for _, r in summ.iterrows():
        print(f"{r['model']:<18s} {r['roc_auc_mean']:.4f}+/-{r['roc_auc_std']:.4f} "
              f"{r['brier_mean']:10.4f}  {r['label']}")

    dec = decompose(fold_df, oof, y_all, genes_all, tag="with_within_gene_rna")
    dec.to_csv(ML_DIR / "05d_decomposition.csv", index=False)
    print("\nDecomposition:")
    for _, r in dec.iterrows():
        print(f"  {r['term']:<24s} dAUC={r['delta_oof']:+.4f}  "
              f"95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  p={r['p_boot']:.3f}")

    # ---- within-gene / within-tissue discrimination ----
    section("Part B: within-group discrimination")
    wg_rows = []
    for name, p in oof.items():
        valid = ~np.isnan(p)
        for scope, grouping in [("within_gene", genes_all),
                                ("within_tissue", df[GROUP_COL].astype(str).values)]:
            res = within_group_auc(y_all[valid], p[valid], grouping[valid])
            res.update({"model": name, "scope": scope,
                        "pooled_auc": roc_auc_score(y_all[valid], p[valid])})
            wg_rows.append(res)
    wg_df = pd.DataFrame(wg_rows)
    wg_df.to_csv(ML_DIR / "05d_within_gene_auc.csv", index=False)

    for scope in ["within_gene", "within_tissue"]:
        sub = wg_df[wg_df["scope"] == scope]
        print(f"\n{scope}:")
        print(f"{'model':<18s} {'pooled':>8s} {'mean':>8s} {'median':>8s} {'weighted':>9s}")
        for _, r in sub.iterrows():
            print(f"{r['model']:<18s} {r['pooled_auc']:8.4f} {r['mean_auc']:8.4f} "
                  f"{r['median_auc']:8.4f} {r['weighted_auc']:9.4f}")

    print("\nKey comparison: within-gene AUC of M0_rna_old (05c's rna_rank) vs")
    print("M0_rna_new. If the new block does not move it, absolute abundance is")
    print("not the limiting factor and 05c's null stands unqualified.")
else:
    wg_df = None
    dec = None


# ===================================================================
# PART D: gene-identity bridge (DELIBERATELY LEAKY -- upper bound only)
# ===================================================================
if RUN_GENE_IDENTITY_BRIDGE:
    section("Part D: gene-identity bridge (leaky upper bound)")
    ladder_small_full = build_ladder(GENE_BLOCK, GROUP_COL)
    keep = ("M1_rna_gene", "M3b_rna_x_grp", "M4_free")
    ladder_small = {k: v for k, v in ladder_small_full.items() if k in keep}

    bridge_rows = []

    for arm, splitter, split_arg in [
        ("gene_grouped (honest)", GroupKFold(n_splits=N_FOLDS), {"groups": genes_all}),
        ("row_random (leaky)", KFold(n_splits=N_FOLDS, shuffle=True,
                                     random_state=SEED), {}),
    ]:
        print(f"\n--- arm: {arm} ---")
        fd, oo = run_ladder(df, ladder_small, PARAMS, splitter, split_arg,
                            verbose=False)
        w = fd.pivot(index="fold", columns="model", values="roc_auc")
        for m in keep:
            bridge_rows.append({"arm": arm, "gene_target_encoding": False,
                                "model": m, "auc_mean": float(w[m].mean()),
                                "auc_std": float(w[m].std(ddof=1))})
        d = (w["M4_free"] - w["M3b_rna_x_grp"]).values
        bridge_rows.append({"arm": arm, "gene_target_encoding": False,
                            "model": "GENE_x_GROUP_delta",
                            "auc_mean": float(np.mean(d)),
                            "auc_std": float(np.std(d, ddof=1))})
        print(f"  M1={w['M1_rna_gene'].mean():.4f}  "
              f"M3b={w['M3b_rna_x_grp'].mean():.4f}  "
              f"M4={w['M4_free'].mean():.4f}  "
              f"gene x tissue delta={np.mean(d):+.4f}")

    # ---- explicit in-fold gene target encoding ----

    ladder_te_full = build_ladder(GENE_BLOCK + ["gene_te"], GROUP_COL)
    ladder_te = {k: v for k, v in ladder_te_full.items() if k in keep}

    for arm, splitter, split_arg in [
        ("gene_grouped (honest)", GroupKFold(n_splits=N_FOLDS), {"groups": genes_all}),
        ("row_random (leaky)", KFold(n_splits=N_FOLDS, shuffle=True,
                                     random_state=SEED), {}),
    ]:
        fold_rows, oof_te = [], {m: np.full(len(df), np.nan) for m in ladder_te}
        for fold_i, (tr, te) in enumerate(splitter.split(df, **split_arg)):
            d_tr = df.iloc[tr]
            prior = d_tr["y_bin"].mean()
            stats = d_tr.groupby("ensembl_id")["y_bin"].agg(["sum", "size"])
            enc = ((stats["sum"] + prior * TE_SMOOTHING)
                   / (stats["size"] + TE_SMOOTHING))
            df_f = df.copy()
            df_f["gene_te"] = df_f["ensembl_id"].map(enc).fillna(prior)
            y_tr = df_f.iloc[tr]["y_bin"]
            y_te = df_f.iloc[te]["y_bin"].values
            for name, spec in ladder_te.items():
                proba = fit_predict(df_f.iloc[tr][spec["cols"]], y_tr,
                                    df_f.iloc[te][spec["cols"]], PARAMS,
                                    cat_features=spec["cat"],
                                    interaction_cst=spec["cst"])
                fold_rows.append({"model": name, "fold": fold_i,
                                  "roc_auc": roc_auc_score(y_te, proba)})
                oof_te[name][te] = proba
        w = pd.DataFrame(fold_rows).pivot(index="fold", columns="model",
                                          values="roc_auc")
        for m in keep:
            bridge_rows.append({"arm": arm, "gene_target_encoding": True,
                                "model": m, "auc_mean": float(w[m].mean()),
                                "auc_std": float(w[m].std(ddof=1))})
        d = (w["M4_free"] - w["M3b_rna_x_grp"]).values
        bridge_rows.append({"arm": arm, "gene_target_encoding": True,
                            "model": "GENE_x_GROUP_delta",
                            "auc_mean": float(np.mean(d)),
                            "auc_std": float(np.std(d, ddof=1))})
        print(f"  {arm:<24s} +TE  M1={w['M1_rna_gene'].mean():.4f}  "
              f"M4={w['M4_free'].mean():.4f}  "
              f"gene x tissue delta={np.mean(d):+.4f}")

    bridge_df = pd.DataFrame(bridge_rows)
    bridge_df.to_csv(ML_DIR / "05d_gene_identity_bridge.csv", index=False)
else:
    bridge_df = None


# ===================================================================
# PART E: variance-partition diagnostics
# ===================================================================
if RUN_VARIANCE_DIAGNOSTICS:
    section("Part E: variance partitioning diagnostics")

    scores_path = ML_DIR / "discordance_scores.csv"
    prof_path = ML_DIR / "gene_discordance_profiles.csv"
    if not scores_path.exists():
        print(f"SKIP: {scores_path} not found -- run 05_discordance_binary.py first")
    else:
        obs = pd.read_csv(scores_path)
        print(f"Loaded discordance_scores.csv: {obs.shape}")

        part_rows = []
        for value_col in ["discordance_residual", "y_bin", "protein_score"]:
            if value_col not in obs.columns:
                continue
            d = obs[["ensembl_id", "ts_tissue", value_col]].dropna()
            cell = (d.groupby(["ensembl_id", "ts_tissue"])[value_col]
                    .mean().reset_index())
            # balance the design the same way misc_analysis.py does
            n_t = cell["ts_tissue"].nunique()
            cnt = cell.groupby("ensembl_id")["ts_tissue"].nunique()
            cell = cell[cell["ensembl_id"].isin(cnt[cnt >= 0.8 * n_t].index)]
            r = partition_ss(cell, value_col)
            r["scope"] = "all_genes"
            part_rows.append(r)
            print(f"  {value_col:<22s} gene={r['pct_gene']:5.1f}%  "
                  f"tissue={r['pct_tissue']:5.1f}%  "
                  f"GxT={r['pct_interaction']:5.1f}%  "
                  f"(F_gene={r['F_gene']:.1f}, F_tissue={r['F_tissue']:.1f})")

        # --- E2: permutation null for the SS shares ---

        d = obs[["ensembl_id", "ts_tissue", "discordance_residual"]].dropna()
        cell_resid = (d.groupby(["ensembl_id", "ts_tissue"])["discordance_residual"]
                      .mean().reset_index())
        n_t = cell_resid["ts_tissue"].nunique()
        cnt = cell_resid.groupby("ensembl_id")["ts_tissue"].nunique()
        cell_resid = cell_resid[cell_resid["ensembl_id"].isin(
            cnt[cnt >= 0.8 * n_t].index)]

        null_df = partition_null(cell_resid, "discordance_residual")
        null_df.to_csv(ML_DIR / "05d_variance_partition_null.csv", index=False)
        obs_part = partition_ss(cell_resid, "discordance_residual")
        print(f"  {'term':<14s} {'observed':>10s} {'null mean':>10s} "
              f"{'null 95%':>18s}")
        for term, key in [("gene", "pct_gene"), ("tissue", "pct_tissue"),
                          ("gene x tissue", "pct_interaction")]:
            lo, hi = np.percentile(null_df[key], [2.5, 97.5])
            print(f"  {term:<14s} {obs_part[key]:9.1f}% {null_df[key].mean():9.1f}% "
                  f"  [{lo:.1f}%, {hi:.1f}%]")

        # --- E3: split-half reliability using cell types as replicates ---

        VALUE_COLS = ["discordance_residual", "protein_score"]
        rel_rows = []
        for value_col in VALUE_COLS:
            rel = split_half_reliability(obs, value_col)
            if rel.empty:
                print(f"  {value_col}: not enough cells with >=2 cell types")
                continue
            row = {"value": value_col, "scope": "all_genes",
                   "n_genes": obs["ensembl_id"].nunique()}
            print(f"\n  --- {value_col} ---")
            for eff, lab in [("gene_eff", "gene effect"),
                             ("tissue_eff", "tissue effect"),
                             ("inter", "gene x tissue effect")]:
                vals = rel[eff].dropna()
                sb = rel.get(eff + "_sb", pd.Series(dtype=float)).dropna()
                row[f"r_{eff}"] = float(vals.mean())
                row[f"sb_{eff}"] = float(sb.mean()) if len(sb) else np.nan
                print(f"  {lab:<24s} split-half r={vals.mean():+.3f} "
                      f"+/-{vals.std(ddof=1):.3f}"
                      + (f"   Spearman-Brown={sb.mean():+.3f}" if len(sb) else ""))
            rel_rows.append(row)
        print("\n  A term that reproduces across independent halves is signal.")
        print("  A term near zero is noise wearing an interaction label.")

        # --- E4: the class-conditional partition is conditioned on the outcome ---

        if prof_path.exists():
            prof = pd.read_csv(prof_path)
            g2c = prof.set_index("ensembl_id")["gene_class"]
            CLASSES = ["consistently_concordant", "variable",
                       "consistently_suppressed"]

            for value_col in VALUE_COLS:
                cellv = cell_matrix(obs, value_col)
                cellv["gene_class"] = cellv["ensembl_id"].map(g2c)
                print(f"\n  --- {value_col} ---")
                print(f"  {'class':<26s}{'gene':>8s}{'tissue':>8s}{'GxT':>8s}"
                      f"{'GxT null':>10s}{'n_genes':>9s}")
                for cls in CLASSES:
                    sub = cellv[cellv["gene_class"] == cls]
                    if sub["ensembl_id"].nunique() < 5:
                        continue
                    r = partition_ss(sub, value_col)
                    nl = partition_null(sub, value_col, n_perm=50)
                    r["scope"] = cls
                    r["null_interaction"] = float(nl["pct_interaction"].mean())
                    r["null_gene"] = float(nl["pct_gene"].mean())
                    r["null_tissue"] = float(nl["pct_tissue"].mean())
                    part_rows.append(r)
                    print(f"  {cls:<26s}{r['pct_gene']:7.1f}%{r['pct_tissue']:7.1f}%"
                          f"{r['pct_interaction']:7.1f}%"
                          f"{r['null_interaction']:9.1f}%"
                          f"{sub['ensembl_id'].nunique():9d}")

                print(f"\n  {'class':<26s}{'SB gene':>10s}{'SB tissue':>11s}"
                      f"{'SB GxT':>9s}")
                for cls in CLASSES:
                    genes_c = set(g2c[g2c == cls].index)
                    rel_c = split_half_reliability(obs, value_col,
                                                   subset_genes=genes_c)
                    if rel_c.empty:
                        continue
                    row = {"value": value_col, "scope": cls,
                           "n_genes": len(genes_c)}
                    for eff in ("gene_eff", "tissue_eff", "inter"):
                        vals = rel_c[eff].dropna()
                        sbv = rel_c.get(eff + "_sb", pd.Series(dtype=float)).dropna()
                        row[f"r_{eff}"] = float(vals.mean()) if len(vals) else np.nan
                        row[f"sb_{eff}"] = float(sbv.mean()) if len(sbv) else np.nan
                    rel_rows.append(row)
                    print(f"  {cls:<26s}{row['sb_gene_eff']:>+10.3f}"
                          f"{row['sb_tissue_eff']:>+11.3f}{row['sb_inter']:>+9.3f}")

        part_df = pd.DataFrame(part_rows)
        part_df.to_csv(ML_DIR / "05d_variance_partition.csv", index=False)
        rel_df = pd.DataFrame(rel_rows)
        rel_df.to_csv(ML_DIR / "05d_effect_reliability.csv", index=False)

        corr_rows = []
        for _, p in part_df.iterrows():
            m = rel_df[(rel_df["value"] == p["value"])
                       & (rel_df["scope"] == p["scope"])]
            if m.empty:
                continue
            m = m.iloc[0]
            tg = p["pct_gene"] * m["sb_gene_eff"]
            tt = p["pct_tissue"] * m["sb_tissue_eff"]
            ti = p["pct_interaction"] * m["sb_inter"]
            corr_rows.append({
                "value": p["value"], "scope": p["scope"],
                "raw_gene": p["pct_gene"], "raw_tissue": p["pct_tissue"],
                "raw_interaction": p["pct_interaction"],
                "corrected_gene": tg, "corrected_tissue": tt,
                "corrected_interaction": ti,
                "corrected_noise": 100.0 - (tg + tt + ti),
                "n_genes": p["n_genes"]})

        corr_df = pd.DataFrame(corr_rows)
        corr_df.to_csv(ML_DIR / "05d_variance_partition_corrected.csv", index=False)

        for value_col in VALUE_COLS:
            sub = corr_df[corr_df["value"] == value_col]
            if sub.empty:
                continue
            print(f"  --- {value_col} ---")
            print(f"{'scope':<26s}{'gene':>8s}{'tissue':>8s}{'GxT':>8s}"
                  f"{'noise':>8s}")
            for _, r in sub.iterrows():
                print(f"{r['scope']:<26s}{r['corrected_gene']:7.1f}%"
                      f"{r['corrected_tissue']:7.1f}%"
                      f"{r['corrected_interaction']:7.1f}%"
                      f"{r['corrected_noise']:7.1f}%")
            print()
else:
    part_rows = None
    null_df = None


# ===================================================================
# Figures
# ===================================================================
section("Figures")

if wg_df is not None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = wg_df[wg_df["scope"] == "within_gene"]
    x = np.arange(len(sub))
    ax.bar(x - 0.2, sub["pooled_auc"], width=0.4, color="#bbbbbb", label="pooled AUC")
    ax.bar(x + 0.2, sub["weighted_auc"], width=0.4, color="#228833",
           label="within-gene AUC")
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["model"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Does within-gene RNA context restore within-gene discrimination?")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05d_within_gene_auc.png", dpi=300)
    plt.close()

if RUN_VARIANCE_DIAGNOSTICS and 'null_df' in dir() and null_df is not None:
    fig, ax = plt.subplots(figsize=(8, 5))
    terms = ["pct_gene", "pct_tissue", "pct_interaction"]
    labels = ["gene", "tissue", "gene x tissue"]
    xpos = np.arange(len(terms))
    ax.bar(xpos - 0.2, [obs_part[t] for t in terms], width=0.4,
           color="#4477aa", label="observed")
    ax.bar(xpos + 0.2, [null_df[t].mean() for t in terms], width=0.4,
           yerr=[null_df[t].std(ddof=1) for t in terms],
           color="#ee6677", ecolor="gray", capsize=4, label="permuted null")
    ax.set_xticks(xpos); ax.set_xticklabels(labels)
    ax.set_ylabel("% of sum of squares")
    ax.set_title("SS shares are not df-adjusted:\nhow much 'interaction' survives "
                 "when all structure is destroyed?")
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05d_variance_partition.png", dpi=300)
    plt.close()

if bridge_df is not None and len(bridge_df):
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = bridge_df[bridge_df["model"] != "GENE_x_GROUP_delta"].copy()
    sub["arm_te"] = sub["arm"] + np.where(sub["gene_target_encoding"], " +TE", "")
    for i, (arm, g) in enumerate(sub.groupby("arm_te")):
        ax.bar(np.arange(len(g)) + i * 0.2 - 0.3, g["auc_mean"], width=0.2,
               yerr=g["auc_std"], capsize=3, label=arm)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["M1", "M3b", "M4"])
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Gene-identity bridge (row-random arms LEAK -- upper bound only)")
    ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05d_gene_identity_bridge.png", dpi=300)
    plt.close()

print(f"Figures saved to {FIG_DIR}")


# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")

if dec is not None:
    d = dec.set_index("term")
    if "rna_within_gene_context" in d.index:
        r = d.loc["rna_within_gene_context"]
        print(f"Within-gene RNA context is worth dAUC = {r['delta_oof']:+.4f} "
              f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    if "GENE_x_GROUP" in d.index:
        r = d.loc["GENE_x_GROUP"]
        print(f"GENE x TISSUE, with the model given a fair within-gene signal: "
              f"dAUC = {r['delta_oof']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] "
              f"p={r['p_boot']:.3f}")

if wg_df is not None:
    g = wg_df[wg_df["scope"] == "within_gene"].set_index("model")
    for m in ["M0_rna_old", "M0_rna_new", "M1_rna_gene", "M4_free"]:
        if m in g.index:
            print(f"  within-gene AUC {m:<14s} = {g.loc[m, 'weighted_auc']:.4f}")
