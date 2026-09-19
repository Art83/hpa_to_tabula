import numpy as np
import pandas as pd
import math
import collections

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    balanced_accuracy_score,
    f1_score
)
from scipy.stats import spearmanr, fisher_exact, pearsonr
from scipy.special import betaln
from sklearn.ensemble import HistGradientBoostingClassifier

N_TOP_FEATURES = 15
N_FOLDS = 5
MIN_DETECTED = 3      # at least this many tissues for a stable median
N_BOOTSTRAP = 1000
N_PERMUTATIONS = 1000
SEED = 42

def section(title):
    print(f"\n{'=' * 60}")
    print(f"{title}")
    print(f"{'=' * 60}\n")


def compute_metrics(y_true, y_prob, y_pred=None):
    """Compute a comprehensive metric dict."""
    if y_pred is None:
        y_pred = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def bootstrap_ci(y_true, y_prob, metric_fn=roc_auc_score, n_boot=1000,
                  ci=0.95, seed=42):
    """Bootstrap 95% CI for a metric."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        try:
            scores.append(metric_fn(y_true[idx], y_prob[idx]))
        except ValueError:
            continue
    alpha = (1 - ci) / 2
    return np.percentile(scores, [alpha * 100, (1 - alpha) * 100])


def cluster_bootstrap_ci(y_true, y_prob, groups, metric_fn=roc_auc_score,
                         n_boot=1000, ci=0.95, seed=42):
    """Group-level (cluster) bootstrap CI. Resamples whole groups (genes)
    with replacement so within-gene correlation of observations is respected.
    Returns (point_estimate, lo, hi)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    groups = np.asarray(groups)

    # Map each gene -> its row indices, computed once
    order = np.argsort(groups, kind="stable")
    uniq, starts = np.unique(groups[order], return_index=True)
    idx_by_group = dict(zip(uniq, np.split(order, starts[1:])))
    n_groups = len(uniq)

    point = metric_fn(y_true, y_prob)
    scores = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=n_groups, replace=True)
        rows = np.concatenate([idx_by_group[g] for g in sampled])
        yt = y_true[rows]
        if yt.min() == yt.max():       # degenerate single-class resample
            continue
        scores.append(metric_fn(yt, y_prob[rows]))

    lo, hi = np.percentile(scores, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point, lo, hi


def compute_binary_metrics(y_true, y_prob, y_pred=None):
    """Comprehensive binary classification metrics."""
    if y_pred is None:
        y_pred = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def compute_ordinal_metrics(y_true, y_pred_continuous):
    """Metrics for ordinal prediction."""
    y_pred_round = np.clip(np.round(y_pred_continuous), 0, 3).astype(int)
    rho, pval = spearmanr(y_true, y_pred_continuous)
    mae = np.mean(np.abs(y_true - y_pred_continuous))

    # Quadratic weighted kappa
    from sklearn.metrics import cohen_kappa_score
    qwk = cohen_kappa_score(y_true, y_pred_round, weights="quadratic")

    within1 = np.mean(np.abs(y_true - y_pred_round) <= 1)

    return {
        "spearman_rho": rho,
        "spearman_pval": pval,
        "mae": mae,
        "qwk": qwk,
        "within_1": within1,
    }


def effect_size_r(u_stat, n1, n2):
    return 1 - (2 * u_stat) / (n1 * n2)


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0


def fdr_bh(pvals):
    """Benjamini-Hochberg FDR correction."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked_p = np.empty(n)
    ranked_p[order] = pvals[order] * n / (np.arange(n) + 1)
    # Enforce monotonicity from the right
    for i in range(n - 2, -1, -1):
        ranked_p[order[i]] = min(ranked_p[order[i]], ranked_p[order[i + 1]])
    return np.minimum(ranked_p, 1.0)


def beta_logpdf(x, a, b):
    """Log-PDF of Beta(a,b)."""
    return (a - 1) * np.log(x) + (b - 1) * np.log(1 - x) - betaln(a, b)


def fit_beta_mixture_em(x, n_components, max_iter=300, tol=1e-6, seed=42):
    """
    EM algorithm for beta mixture model.
    Returns: pi (mixing weights), alphas, betas, log-likelihood, BIC.
    """
    rng = np.random.RandomState(seed)
    n = len(x)

    pi = np.ones(n_components) / n_components
    means = np.linspace(0.15, 0.85, n_components)
    alphas = means * 5
    betas_ = (1 - means) * 5

    log_lik_prev = -np.inf

    for iteration in range(max_iter):
        log_resp = np.zeros((n, n_components))
        for k in range(n_components):
            log_resp[:, k] = np.log(pi[k] + 1e-300) + beta_logpdf(x, alphas[k], betas_[k])

        # Normalise
        log_resp_max = log_resp.max(axis=1, keepdims=True)
        resp = np.exp(log_resp - log_resp_max)
        resp /= resp.sum(axis=1, keepdims=True)

        # Log-likelihood
        log_lik = (log_resp_max.ravel() + np.log(resp.sum(axis=1) + 1e-300)).sum()

        Nk = resp.sum(axis=0)
        pi = Nk / n

        for k in range(n_components):
            w = resp[:, k]
            mu_k = (w * x).sum() / (Nk[k] + 1e-10)
            var_k = (w * (x - mu_k) ** 2).sum() / (Nk[k] + 1e-10)
            var_k = max(var_k, 1e-6)
            # Method of moments
            common = mu_k * (1 - mu_k) / var_k - 1
            alphas[k] = max(mu_k * common, 0.1)
            betas_[k] = max((1 - mu_k) * common, 0.1)

        if abs(log_lik - log_lik_prev) < tol:
            break
        log_lik_prev = log_lik

    # BIC: n_params = 3*K - 1 (K alphas, K betas, K-1 free pi)
    n_params = 3 * n_components - 1
    bic = -2 * log_lik + n_params * np.log(n)

    return pi, alphas, betas_, log_lik, bic, resp


def spearman_bootstrap(x, y, n_boot, n_perm, seed):
    """Spearman rho + bootstrap 95% CI + two-sided permutation p-value."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x); y = np.asarray(y)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    rho = spearmanr(x, y).statistic

    idx = rng.integers(0, n, size=(n_boot, n))
    rhos = np.array([spearmanr(x[i], y[i]).statistic for i in idx])
    lo, hi = np.quantile(rhos, [0.025, 0.975])

    null = np.array([spearmanr(x, rng.permutation(y)).statistic
                     for _ in range(n_perm)])
    p_perm = (np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1)
    return rho, lo, hi, p_perm, n


def cliffs_delta_from_u(u_stat, n_a, n_b):
    """Cliff's delta from the Mann-Whitney U statistic."""
    return 2.0 * u_stat / (n_a * n_b) - 1.0


def fisher_or_ci(a, b, c, d):
    if min(a, b, c, d) == 0:
        a, b, c, d = a+.5, b+.5, c+.5, d+.5
    or_val = (a*d) / (b*c)
    se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    ci_lo = math.exp(math.log(or_val) - 1.96*se)
    ci_hi = math.exp(math.log(or_val) + 1.96*se)
    _, p = fisher_exact([[a, b], [c, d]])
    return or_val, ci_lo, ci_hi, p


def get_consensus_params(params_list):
    consensus = {}
    for key in params_list[0].keys():
        values = [p[key] for p in params_list]
        if isinstance(values[0], str):
            consensus[key] = collections.Counter(values).most_common(1)[0][0]
        elif isinstance(values[0], int):
            consensus[key] = int(np.median(values))
        else:
            consensus[key] = float(np.mean(values))
    return consensus


def make_tissue_pivot(imp_df, n_top_feats=N_TOP_FEATURES, exclude_rna=False):
    """Build tissue x feature pivot, selecting top N features by mean importance."""
    if exclude_rna:
        imp_df = imp_df[imp_df["feature"] != "rna_rank"].copy()
    pivot = imp_df.pivot_table(
        index="tissue", columns="feature", values="importance", aggfunc="mean"
    )
    top_feats = pivot.mean().nlargest(n_top_feats).index
    return pivot[top_feats]


def fit_predict(X_tr, y_tr, X_te, params, cat_features=None, interaction_cst=None):
    """Fit one HistGradientBoostingClassifier and return P(y=1) on X_te."""
    clf = HistGradientBoostingClassifier(
        **params,
        categorical_features=cat_features,
        interaction_cst=interaction_cst,
    )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)[:, 1]

def within_group_auc(y, p, groups):
    tmp = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)})
    aucs, weights, sizes = [], [], []
    for _, sub in tmp.groupby("g", sort=False):
        yy = sub["y"].values
        n_pos = int(yy.sum())
        n_neg = len(yy) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        aucs.append(roc_auc_score(yy, sub["p"].values))
        weights.append(n_pos * n_neg)
        sizes.append(len(yy))

    if not aucs:
        return {"mean_auc": np.nan, "median_auc": np.nan, "weighted_auc": np.nan,
                "n_groups_scored": 0, "n_groups_total": tmp["g"].nunique(),
                "median_group_size": np.nan}

    aucs = np.asarray(aucs, dtype=float)
    weights = np.asarray(weights, dtype=float)
    return {
        "mean_auc": float(aucs.mean()),
        "median_auc": float(np.median(aucs)),
        "weighted_auc": float((aucs * weights).sum() / weights.sum()),
        "n_groups_scored": len(aucs),
        "n_groups_total": int(tmp["g"].nunique()),
        "median_group_size": float(np.median(sizes)),
    }


def paired_cluster_bootstrap_delta(y, p_a, p_b, groups, n_boot=1000,
                                   metric_fn=roc_auc_score, seed=42):

    rng = np.random.default_rng(seed)
    y = np.asarray(y); p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    groups = np.asarray(groups)

    order = np.argsort(groups, kind="stable")
    uniq, starts = np.unique(groups[order], return_index=True)
    idx_by_group = dict(zip(uniq, np.split(order, starts[1:])))
    n_groups = len(uniq)

    point = metric_fn(y, p_a) - metric_fn(y, p_b)

    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=n_groups, replace=True)
        rows = np.concatenate([idx_by_group[g] for g in sampled])
        yy = y[rows]
        if yy.min() == yy.max():
            continue
        deltas.append(metric_fn(yy, p_a[rows]) - metric_fn(yy, p_b[rows]))

    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided proportion of bootstrap deltas on the other side of zero
    p_two = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    p_two = min(p_two, 1.0)
    return float(point), float(lo), float(hi), float(p_two)


def build_ladder(feature_cols, group_col):
    cols_no_grp = list(dict.fromkeys(["rna_rank"] + feature_cols))
    cols_with_grp = cols_no_grp + [group_col]

    idx_rna = 0
    idx_grp = len(cols_with_grp) - 1
    others = set(range(len(cols_with_grp))) - {idx_grp}

    cst_additive = [{idx_grp}, others]                 # no tissue x anything
    cst_rna_only = [{idx_grp, idx_rna}, others]        # tissue x rna allowed

    rna_only = ["rna_rank"]
    rna_grp = ["rna_rank", group_col]
    idx_grp_small = 1
    others_small = {0}

    return {
        "M0_rna": {
            "cols": rna_only, "cat": None, "cst": None,
            "label": "rna_rank",
        },
        "M1_rna_gene": {
            "cols": cols_no_grp, "cat": None, "cst": None,
            "label": "rna + gene",
        },
        "M2a_rna_grp_additive": {
            "cols": rna_grp, "cat": [group_col],
            "cst": [{idx_grp_small}, others_small],
            "label": f"rna + {group_col} (additive)",
        },
        "M2b_rna_grp_free": {
            "cols": rna_grp, "cat": [group_col], "cst": None,
            "label": f"rna + {group_col} (free)",
        },
        "M3a_additive": {
            "cols": cols_with_grp, "cat": [group_col], "cst": cst_additive,
            "label": f"rna + gene + {group_col} (additive)",
        },
        "M3b_rna_x_grp": {
            "cols": cols_with_grp, "cat": [group_col], "cst": cst_rna_only,
            "label": f"rna + gene + {group_col} (rna x {group_col})",
        },
        "M4_free": {
            "cols": cols_with_grp, "cat": [group_col], "cst": None,
            "label": f"rna + gene + {group_col} (free)",
        },
    }


DECOMPOSITION = [
    ("tissue_main_effect",   "M3a_additive",  "M1_rna_gene"),
    ("rna_x_group",          "M3b_rna_x_grp", "M3a_additive"),
    ("GENE_x_GROUP",         "M4_free",       "M3b_rna_x_grp"),
    ("rna_x_group_nogene",   "M2b_rna_grp_free", "M2a_rna_grp_additive"),
    ("gene_features_total",  "M1_rna_gene",   "M0_rna"),
]


def run_ladder(df, ladder, params, gkf, genes, oof_store=True, verbose=True):
    fold_rows = []
    oof = {name: np.full(len(df), np.nan) for name in ladder} if oof_store else {}
    fold_assign = np.full(len(df), -1)

    for fold_i, (tr, te) in enumerate(gkf.split(df, groups=genes)):
        fold_assign[te] = fold_i
        y_tr = df.iloc[tr]["y_bin"]
        y_te = df.iloc[te]["y_bin"].values

        if verbose:
            print(f"  fold {fold_i + 1}/{N_FOLDS}  train={len(tr):,}  test={len(te):,}")

        for name, spec in ladder.items():
            proba = fit_predict(
                df.iloc[tr][spec["cols"]], y_tr, df.iloc[te][spec["cols"]],
                params, cat_features=spec["cat"], interaction_cst=spec["cst"],
            )
            m = compute_metrics(y_te, proba)
            m.update({"model": name, "label": spec["label"], "fold": fold_i,
                      "n_features": len(spec["cols"])})
            fold_rows.append(m)
            if oof_store:
                oof[name][te] = proba
            if verbose:
                print(f"      {name:<24s} AUC={m['roc_auc']:.4f}")

    return pd.DataFrame(fold_rows), oof, fold_assign


def summarise_ladder(fold_df):
    agg = (fold_df
           .groupby(["model", "label", "n_features"], sort=False)
           .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
                pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
                brier_mean=("brier", "mean"), brier_std=("brier", "std"),
                log_loss_mean=("log_loss", "mean"))
           .reset_index())
    return agg


def decompose(fold_df, oof, y, genes, tag=""):
    """Paired per-fold deltas plus a gene-clustered bootstrap CI on pooled OOF."""
    wide = fold_df.pivot(index="fold", columns="model", values="roc_auc")
    rows = []
    for term, hi_model, lo_model in DECOMPOSITION:
        if hi_model not in wide.columns or lo_model not in wide.columns:
            continue
        fold_deltas = (wide[hi_model] - wide[lo_model]).values
        row = {
            "term": term, "tag": tag,
            "model_hi": hi_model, "model_lo": lo_model,
            "delta_fold_mean": float(np.mean(fold_deltas)),
            "delta_fold_std": float(np.std(fold_deltas, ddof=1)),
            "n_folds_positive": int((fold_deltas > 0).sum()),
        }
        if oof is not None:
            valid = ~np.isnan(oof[hi_model]) & ~np.isnan(oof[lo_model])
            pt, lo, hi, p = paired_cluster_bootstrap_delta(
                y[valid], oof[hi_model][valid], oof[lo_model][valid], genes[valid]
            )
            row.update({"delta_oof": pt, "ci_lo": lo, "ci_hi": hi, "p_boot": p})
        rows.append(row)
    return pd.DataFrame(rows)

def interaction_effects(long, value_col, gene_col="ensembl_id",
                        tissue_col="ts_tissue"):
    """
    Two-way interaction residual on a gene x tissue grid:
        inter = v - gene_mean - tissue_mean + grand
    """
    d = long[[gene_col, tissue_col, value_col]].dropna().copy()
    grand = d[value_col].mean()
    gm = d.groupby(gene_col)[value_col].transform("mean")
    tm = d.groupby(tissue_col)[value_col].transform("mean")
    d["inter"] = d[value_col] - gm - tm + grand
    d["gene_eff"] = gm - grand
    d["tissue_eff"] = tm - grand
    return d


def balance_grid(frames, min_tissues=6):
    """
    Reduce a set of {name: long_df} to one shared, near-balanced gene x tissue
    grid. Every platform must be decomposed on the same grid or the interaction
    effects are not comparable.
    """
    tissues = None
    genes = None
    for name, d in frames.items():
        t = set(d["ts_tissue"].unique())
        g = set(d["ensembl_id"].unique())
        tissues = t if tissues is None else (tissues & t)
        genes = g if genes is None else (genes & g)

    tissues = sorted(tissues)
    print(f"shared tissues ({len(tissues)}): {', '.join(tissues)}")
    print(f"shared genes before completeness filter: {len(genes):,}")

    for name, d in frames.items():
        sub = d[d["ts_tissue"].isin(tissues) & d["ensembl_id"].isin(genes)]
        cnt = sub.groupby("ensembl_id")["ts_tissue"].nunique()
        keep = set(cnt[cnt >= min(min_tissues, len(tissues))].index)
        genes &= keep
        print(f"    after {name}: {len(genes):,} genes")

    out = {}
    for name, d in frames.items():
        out[name] = d[d["ts_tissue"].isin(tissues)
                      & d["ensembl_id"].isin(genes)].copy()
    return out, sorted(genes), tissues


def cross_platform_rho(a, b, name_a, name_b, n_perm=200, seed=42):
    """
    Spearman correlation of interaction effects on shared cells, with a
    within-gene tissue-label permutation null.
    """
    m = a.merge(b, on=["ensembl_id", "ts_tissue"], suffixes=("_a", "_b"))
    if len(m) < 50:
        return None
    rho = spearmanr(m["inter_a"], m["inter_b"]).statistic
    r_p = pearsonr(m["inter_a"], m["inter_b"])[0]

    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        shuffled = (m.groupby("ensembl_id")["inter_b"]
                    .transform(lambda s: rng.permutation(s.values)))
        null.append(spearmanr(m["inter_a"], shuffled).statistic)
    null = np.asarray(null)
    p_emp = (np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1)

    return {
        "platform_a": name_a, "platform_b": name_b,
        "n_cells": len(m), "n_genes": m["ensembl_id"].nunique(),
        "n_tissues": m["ts_tissue"].nunique(),
        "spearman_rho": float(rho), "pearson_r": float(r_p),
        "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
        "null_p95": float(np.percentile(np.abs(null), 95)),
        "p_perm": float(p_emp),
    }


def split_half_interaction(obs, value_col, n_rep=50, seed=42,
                           subset_genes=None):
    """
    Reliability of the interaction effect, using cell types within a (gene,
    tissue) cell as replicates.
    """
    rng = np.random.default_rng(seed)
    d = obs[["ensembl_id", "ts_tissue", "ts_cell_type", value_col]].dropna().copy()
    if subset_genes is not None:
        d = d[d["ensembl_id"].isin(subset_genes)]
    size = d.groupby(["ensembl_id", "ts_tissue"])[value_col].transform("size")
    d = d[size >= 2]
    if d.empty:
        return np.nan, np.nan, 0

    rs, ns = [], []
    for _ in range(n_rep):
        half = rng.integers(0, 2, size=len(d))
        eff = {}
        for h in (0, 1):
            sub = d[half == h]
            cm = (sub.groupby(["ensembl_id", "ts_tissue"])[value_col]
                  .mean().rename("v").reset_index())
            e = interaction_effects(cm, "v")
            eff[h] = e.set_index(["ensembl_id", "ts_tissue"])["inter"]
        common = eff[0].index.intersection(eff[1].index)
        if len(common) < 100:
            continue
        a, b = eff[0].loc[common].values, eff[1].loc[common].values
        if np.std(a) == 0 or np.std(b) == 0:
            continue
        rs.append(pearsonr(a, b)[0])
        ns.append(len(common))
    if not rs:
        return np.nan, np.nan, 0
    r = float(np.mean(rs))
    sb = 2 * r / (1 + r) if r > -1 else np.nan
    return r, float(sb), int(np.mean(ns))


def classify_genes(scores_df, rna_high, supp_thresh, conc_thresh,
                   min_high_rna_obs=5):
    high_rna = scores_df[scores_df["rna_rank"] > rna_high]
    supp_rate = high_rna.groupby("ensembl_id")["y_bin"].agg(
        suppression_rate=lambda x: 1 - x.mean(),
        n_high_rna="size",
    ).reset_index()

    enough = supp_rate["n_high_rna"] >= min_high_rna_obs
    supp_rate["gene_class"] = "variable"
    supp_rate.loc[enough & (supp_rate["suppression_rate"] > supp_thresh),
    "gene_class"] = CLASS_SUPP
    supp_rate.loc[enough & (supp_rate["suppression_rate"] < conc_thresh),
    "gene_class"] = CLASS_CONC
    supp_rate.loc[~enough, "gene_class"] = "low_expression"
    return supp_rate


def enrichment_or(gene_class_df, class_name, target_set, background_genes):
    """Fisher exact test: is `class_name` enriched for drug targets?"""
    in_class = set(gene_class_df.loc[
                       gene_class_df["gene_class"] == class_name, "ensembl_id"])
    not_in_class = background_genes - in_class

    a = len(in_class & target_set)
    b = len(in_class - target_set)
    c = len(not_in_class & target_set)
    d = len(not_in_class - target_set)

    if min(a, b, c, d) == 0:
        or_val = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    else:
        or_val = (a * d) / (b * c)

    _, pval = fisher_exact([[a, b], [c, d]])
    return or_val, pval, a, len(in_class)


def jaccard(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b) if (set_a | set_b) else 0.0


def classifiable_universe(gc):
    """Background = genes that received a real class at these thresholds."""
    return set(gc.loc[gc["gene_class"].isin(CLASSIFIABLE), "ensembl_id"])


def add_within_gene_rna(df):
    df = df.copy()
    df["rna_mean_log"] = np.log1p(df["rna_mean"])
    g = df.groupby("ensembl_id")["rna_mean_log"]
    df["rna_gene_mean"] = g.transform("mean")
    df["rna_gene_std"] = g.transform("std")
    std = df["rna_gene_std"].replace(0.0, np.nan)
    df["rna_z_in_gene"] = (df["rna_mean_log"] - df["rna_gene_mean"]) / std
    df["rna_rank_in_gene"] = g.rank(pct=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def summarise(fold_df):
    return (fold_df.groupby(["model", "label", "n_features"], sort=False)
            .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
                 pr_auc_mean=("pr_auc", "mean"), brier_mean=("brier", "mean"))
            .reset_index())


def decompose(fold_df, oof, y, genes, tag=""):
    wide = fold_df.pivot(index="fold", columns="model", values="roc_auc")
    rows = []
    for term, hi, lo in DECOMPOSITION:
        if hi not in wide.columns or lo not in wide.columns:
            continue
        fd = (wide[hi] - wide[lo]).values
        valid = ~np.isnan(oof[hi]) & ~np.isnan(oof[lo])
        pt, cl, ch, p = paired_cluster_bootstrap_delta(
            y[valid], oof[hi][valid], oof[lo][valid], genes[valid])
        rows.append({"term": term, "tag": tag, "model_hi": hi, "model_lo": lo,
                     "delta_fold_mean": float(np.mean(fd)),
                     "delta_fold_std": float(np.std(fd, ddof=1)),
                     "n_folds_positive": int((fd > 0).sum()),
                     "delta_oof": pt, "ci_lo": cl, "ci_hi": ch, "p_boot": p})
    return pd.DataFrame(rows)


def partition_ss(cell, value_col, gene_col="ensembl_id", tissue_col="ts_tissue"):
    v = cell[value_col]
    grand = v.mean()
    gm = cell.groupby(gene_col)[value_col].transform("mean")
    tm = cell.groupby(tissue_col)[value_col].transform("mean")
    ss_g = ((gm - grand) ** 2).sum()
    ss_t = ((tm - grand) ** 2).sum()
    ss_i = ((v - gm - tm + grand) ** 2).sum()
    ss_tot = ((v - grand) ** 2).sum()
    n_g = cell[gene_col].nunique()
    n_t = cell[tissue_col].nunique()
    df_g, df_t = n_g - 1, n_t - 1
    df_i = max(df_g * df_t, 1)
    return {
        "value": value_col, "n_genes": n_g, "n_tissues": n_t, "n_cells": len(cell),
        "pct_gene": ss_g / ss_tot * 100, "pct_tissue": ss_t / ss_tot * 100,
        "pct_interaction": ss_i / ss_tot * 100,
        "ms_gene": ss_g / df_g, "ms_tissue": ss_t / df_t, "ms_interaction": ss_i / df_i,
        "F_gene": (ss_g / df_g) / (ss_i / df_i), "F_tissue": (ss_t / df_t) / (ss_i / df_i),
    }


def cell_matrix(obs, value_col, min_coverage=0.8):
    d = obs[["ensembl_id", "ts_tissue", value_col]].dropna()
    cell = d.groupby(["ensembl_id", "ts_tissue"])[value_col].mean().reset_index()
    n_t = cell["ts_tissue"].nunique()
    cnt = cell.groupby("ensembl_id")["ts_tissue"].nunique()
    keep = cnt[cnt >= min_coverage * n_t].index
    return cell[cell["ensembl_id"].isin(keep)].copy()


def partition_null(cell, value_col, n_perm=200, seed=42):
    rng = np.random.default_rng(seed)
    tmp = cell.copy()
    rows = []
    vals = tmp[value_col].values
    for _ in range(n_perm):
        tmp[value_col] = rng.permutation(vals)
        r = partition_ss(tmp, value_col)
        rows.append({k: r[k] for k in ("pct_gene", "pct_tissue", "pct_interaction")})
    return pd.DataFrame(rows)


def split_half_reliability(obs, value_col, n_rep=50, seed=42,
                           subset_genes=None):
    rng = np.random.default_rng(seed)
    obs = obs[["ensembl_id", "ts_tissue", "ts_cell_type", value_col]].dropna().copy()
    if subset_genes is not None:
        obs = obs[obs["ensembl_id"].isin(subset_genes)]
    # keep only (gene, tissue) cells with >= 2 cell types
    size = obs.groupby(["ensembl_id", "ts_tissue"])[value_col].transform("size")
    obs = obs[size >= 2]
    if obs.empty:
        return pd.DataFrame()

    out = []
    for rep in range(n_rep):
        half = rng.integers(0, 2, size=len(obs))
        res = {}
        for h in (0, 1):
            sub = obs[half == h]
            cm = (sub.groupby(["ensembl_id", "ts_tissue"])[value_col]
                  .mean().rename("v").reset_index())
            grand = cm["v"].mean()
            gm = cm.groupby("ensembl_id")["v"].transform("mean")
            tm = cm.groupby("ts_tissue")["v"].transform("mean")
            cm["inter"] = cm["v"] - gm - tm + grand
            cm["gene_eff"] = gm - grand
            cm["tissue_eff"] = tm - grand
            res[h] = cm.set_index(["ensembl_id", "ts_tissue"])
        common = res[0].index.intersection(res[1].index)
        if len(common) < 100:
            continue
        row = {"rep": rep, "n_cells": len(common)}
        for eff in ("gene_eff", "tissue_eff", "inter"):
            a = res[0].loc[common, eff].values
            b = res[1].loc[common, eff].values
            if np.std(a) == 0 or np.std(b) == 0:
                row[eff] = np.nan
                continue
            r = pearsonr(a, b)[0]
            row[eff] = r
            row[eff + "_sb"] = 2 * r / (1 + r) if r > -1 else np.nan
        out.append(row)
    return pd.DataFrame(out)