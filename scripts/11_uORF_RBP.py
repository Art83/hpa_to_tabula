"""
Extension
Post-hoc analysis: effect sizes of uORF and RBP features on
concordant vs suppressed gene classes.
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ML_DIR, RES_DIR, DATA_DIR
from src.features import UORF_FEATURES, RBP_FEATURES
from src.utils import (cohens_d,
                       section)

ANALYZE_FEATURES = UORF_FEATURES + RBP_FEATURES

FIG_DIR = RES_DIR / "figures"
OUT_DIR = RES_DIR / "tables"

DROP_SECRETED_SUPPRESSED = False

# ============================================================================
# Load master matrix
# ============================================================================
section("Load master feature matrix")

parquet_files = sorted(ML_DIR.glob("df_ml_v4_*.parquet"))
if not parquet_files:
    raise FileNotFoundError(
        "No df_ml_v4_*.parquet found"
    )

df = pd.read_parquet(parquet_files[-1])
print(f"Loaded: {parquet_files[-1].name}  shape={df.shape}")

gene_df = df.drop_duplicates("ensembl_id").set_index("ensembl_id")

missing = [f for f in ANALYZE_FEATURES if f not in gene_df.columns]
if missing:
    print(f"WARNING: {len(missing)} features not found in matrix: {missing}")
    ANALYZE_FEATURES = [f for f in ANALYZE_FEATURES if f in gene_df.columns]

# ============================================================================
# Concordant vs suppressed effect sizes
# ============================================================================
section("Effect sizes: concordant vs consistently suppressed")

profiles_path = ML_DIR / "gene_discordance_profiles.csv"
if not profiles_path.exists():
    raise FileNotFoundError(
        f"gene_discordance_profiles.csv not found at {profiles_path}.\n"
    )

profiles = pd.read_csv(profiles_path)


if DROP_SECRETED_SUPPRESSED:
    list_g = pd.read_csv(DATA_DIR / "list_secreted_suppressed.csv")["ensembl_id"].tolist()
    profiles = profiles[~profiles["ensembl_id"].isin(list_g)]


conc_ids = set(profiles.loc[profiles["gene_class"] == "consistently_concordant", "ensembl_id"])
supp_ids = set(profiles.loc[profiles["gene_class"] == "consistently_suppressed", "ensembl_id"])

print(f"Concordant genes : {len(conc_ids):,}")
print(f"Suppressed genes : {len(supp_ids):,}")

rows = []
for feat in ANALYZE_FEATURES:
    a = gene_df.loc[gene_df.index.isin(conc_ids), feat].dropna()
    b = gene_df.loc[gene_df.index.isin(supp_ids), feat].dropna()
    if len(a) < 10 or len(b) < 10:
        print(f"[skip] {feat}: too few observations (concordant={len(a)}, suppressed={len(b)})")
        continue
    d = cohens_d(a, b)
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    rows.append(dict(
        feature=feat,
        cohens_d=round(d, 3),
        concordant_mean=round(a.mean(), 4),
        suppressed_mean=round(b.mean(), 4),
        p_mwu=p,
    ))

if not rows:
    print("No features had sufficient coverage for validation.")
    sys.exit(0)

summary_df = pd.DataFrame(rows).sort_values("cohens_d", ascending=False)
summary_df.to_csv(OUT_DIR / "extended_feature_summary.csv", index=False)
print(summary_df.to_string(index=False))

# ============================================================================
# Plot
# ============================================================================
section("Plot effect sizes")

fig, ax = plt.subplots(figsize=(7, max(4, len(summary_df) * 0.45)))
colors = ["steelblue" if d > 0 else "tomato" for d in summary_df["cohens_d"]]
ax.barh(summary_df["feature"], summary_df["cohens_d"], color=colors, edgecolor="white")
ax.axvline(0, color="black", lw=0.8)

for i, r in enumerate(summary_df.itertuples()):
    stars = ("***" if r.p_mwu < 0.001
             else "**" if r.p_mwu < 0.01
    else "*" if r.p_mwu < 0.05
    else "ns")
    x = r.cohens_d + (0.01 if r.cohens_d >= 0 else -0.01)
    ha = "left" if r.cohens_d >= 0 else "right"
    ax.text(x, i, stars, va="center", ha=ha, fontsize=8)

ax.set_xlabel("Cohen's d (concordant − suppressed)")
ax.set_title("uORF + RBP features: concordant vs suppressed")
plt.tight_layout()

out_fig = FIG_DIR / "fig_extended_features_effect_size.png"
fig.savefig(out_fig, dpi=300, bbox_inches="tight")
plt.close()
