"""
Extension of Half-life script

Current structure: three-way decomposition + optional mRNA screen.
    Screen: log2_mrna_hl_all < (concordant median - 1 SD)
                         flagged as "mRNA unstable" but NOT exclusive.
    Translational block: Ribo-seq TE < concordant median - 0.5 SD
    Post-translational:  log2_protein_hl < concordant median
    Unexplained: neither of the above (can't explain with current datasets)
"""

import sys
import warnings
import tarfile
import gzip

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from src.config import EXT_DIR, ML_DIR, RES_DIR, DATA_DIR
from src.utils import section, cohens_d

FIG_DIR = RES_DIR / "figures"
TAB_DIR = RES_DIR / "tables"

CLASS_CONCORDANT = "consistently_concordant"
CLASS_SUPPRESSED = "consistently_suppressed"
CLASS_VARIABLE = "variable"
CLASS_ORDER = [CLASS_CONCORDANT, CLASS_VARIABLE, CLASS_SUPPRESSED]
CLASS_COLORS = {
    CLASS_CONCORDANT: "#2196F3",
    CLASS_VARIABLE: "#FF9800",
    CLASS_SUPPRESSED: "#F44336",
}

MECHANISM_COLORS = {
    "Translational block": "#2196F3",
    "Post-translational": "#FF5722",
    "Unexplained": "#607D8B",
}

ID_COL = "gene_symbol"

DROP_SECRETED_SUPPRESSED = False
# ============================================================================
# Load atlas data
# ============================================================================
section("Load atlas data")

profiles = pd.read_csv(ML_DIR / "gene_discordance_profiles.csv")
if DROP_SECRETED_SUPPRESSED:
    list_g = pd.read_csv(DATA_DIR / "list_secreted_suppressed.csv")["ensembl_id"].tolist()
    profiles = profiles[~profiles["ensembl_id"].isin(list_g)]


print(f"Profiles: {len(profiles):,} genes")
print(f"Classes: {profiles['gene_class'].value_counts().to_dict()}")

hl_prot_path = TAB_DIR / "A6_halflife_protein.csv"
hl_mrna_path = TAB_DIR / "A6_halflife_mRNA.csv"

hl_prot = pd.read_csv(hl_prot_path) if hl_prot_path.exists() else None
hl_mrna = pd.read_csv(hl_mrna_path) if hl_mrna_path.exists() else None

if hl_prot is None:
    FileNotFoundError(f"{hl_prot_path.name} not found")

if hl_mrna is not None:
    print(f"mRNA HL: {len(hl_mrna):,} genes")
    # Sanity check for expected column names
    expected = ["log2_mrna_hl_all", "mrna_hl_median_all"]
    missing = [c for c in expected if c not in hl_mrna.columns]
    if missing:
        print(f"WARNING: expected columns missing from mRNA HL file: {missing}")
        print(f"Available: {list(hl_mrna.columns)}")
else:
    FileNotFoundError(f"{hl_mrna_path.name} not found")


# ============================================================================
# Load Ribo-seq TE
# ============================================================================
section("Load Ribo-seq TE")

RPFDB_GZ = EXT_DIR / "H.sapiens_TE_CDS.tar.gz"
te_df = None

if RPFDB_GZ.exists():
    try:
        all_frames = []
        with tarfile.open(RPFDB_GZ, "r:gz") as tar:
            for member in tar.getmembers():
                if not member.name.endswith("_TE_CDS.txt.gz"):
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                with gzip.open(f, "rt") as gz:
                    df = pd.read_csv(gz, sep="\t", index_col=0)
                all_frames.append(df)

        if all_frames:
            combined = pd.concat(all_frames, axis=1)
            combined.index = combined.index.str.split(".").str[0]
            combined.index.name = "ensembl_id"
            te_series = combined.median(axis=1, skipna=True).rename("TE")
            te_df = te_series.reset_index().dropna(subset=["TE"])
            te_df["TE_source"] = "RPFdb"

            if "ensembl_id" in profiles.columns and "gene_symbol" in profiles.columns:
                id_map = profiles[["ensembl_id", "gene_symbol"]].drop_duplicates()
                te_df = te_df.merge(id_map, on="ensembl_id", how="inner")
                te_df = (te_df.groupby("gene_symbol", as_index=False)
                               .agg(TE=("TE", "median"),
                                    TE_source=("TE_source", "first")))
            print(f"TE range: [{te_df['TE'].min():.2f}, "
                  f"{te_df['TE'].max():.2f}]  n={len(te_df):,}")
        else:
            print("No TE files found in archive")
    except Exception as e:
        print(f"Parse error: {e}")

if te_df is None:
    FileNotFoundError("No Ribo-seq TE data")


# ============================================================================
# TE x gene class
# ============================================================================
if te_df is not None:
    section("TE vs gene class")

    merged = profiles.merge(te_df, on=ID_COL, how="inner")
    classes_present = [c for c in CLASS_ORDER if c in merged["gene_class"].values]

    print("TE by class:")
    for cls in classes_present:
        sub = merged.loc[merged["gene_class"] == cls, "TE"].dropna()
        print(f"  {cls:30s}  n={len(sub):,}  median={sub.median():.3f}")

    conc_te = merged.loc[merged["gene_class"] == CLASS_CONCORDANT, "TE"].dropna()
    supp_te = merged.loc[merged["gene_class"] == CLASS_SUPPRESSED, "TE"].dropna()
    if len(conc_te) > 5 and len(supp_te) > 5:
        stat, p = mannwhitneyu(conc_te, supp_te, alternative="two-sided")
        d = cohens_d(conc_te, supp_te)
        print(f"\nConcordant vs Suppressed:  p={p:.3e}  d={d:.3f}")

    te_df.to_csv(TAB_DIR / "riboseq_te_by_class.csv", index=False)

    # Figure: TE violin by class
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_data = [merged.loc[merged["gene_class"] == cls, "TE"].dropna().values
                 for cls in classes_present]
    parts = ax.violinplot(plot_data, positions=range(len(classes_present)),
                          showmedians=True)
    for pc, cls in zip(parts["bodies"], classes_present):
        pc.set_facecolor(CLASS_COLORS.get(cls, "gray"))
        pc.set_alpha(0.7)
    ax.set_xticks(range(len(classes_present)))
    ax.set_xticklabels([f"{c.replace('consistently_','')}\n(n={len(d):,})"
                        for c, d in zip(classes_present, plot_data)])
    ax.axhline(0, color="black", lw=0.8, linestyle="--", alpha=0.5)
    ax.set_ylabel("Translational Efficiency (Ribo/RNA)")
    ax.set_title("Ribo-seq TE by gene discordance class")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_riboseq_te_violin.png", dpi=200, bbox_inches="tight")
    plt.close()


# ============================================================================
# Three-way decomposition
# ============================================================================
section("Three-way decomposition")

if hl_prot is None:
    print("Protein HL data missing")
else:
    supp_genes = profiles.loc[profiles["gene_class"] == CLASS_SUPPRESSED, ID_COL]
    base = pd.DataFrame({ID_COL: supp_genes.values})

    if hl_mrna is not None and "log2_mrna_hl_all" in hl_mrna.columns:
        mrna_cols = [ID_COL, "log2_mrna_hl_all", "mrna_hl_median_all"]
        if "log2_mrna_hl_hem" in hl_mrna.columns:
            mrna_cols.append("log2_mrna_hl_hem")
        base = base.merge(
            hl_mrna[mrna_cols].drop_duplicates(ID_COL),
            on=ID_COL, how="left"
        )
    else:
        base["log2_mrna_hl_all"] = np.nan

    base = base.merge(
        hl_prot[[ID_COL, "log2_protein_hl", "protein_hl_median_all"]]
            .drop_duplicates(ID_COL),
        on=ID_COL, how="left"
    )

    # Merge TE
    if te_df is not None:
        base = base.merge(te_df[[ID_COL, "TE"]], on=ID_COL, how="left")
    else:
        base["TE"] = np.nan

    print(f"Suppressed genes with data coverage:")
    print(f"mRNA HL: {base['log2_mrna_hl_all'].notna().sum():,} / {len(base):,}")
    print(f"Protein HL: {base['log2_protein_hl'].notna().sum():,} / {len(base):,}")
    print(f"Ribo-seq TE: {base['TE'].notna().sum():,} / {len(base):,}")

    conc_ids = profiles.loc[profiles["gene_class"] == CLASS_CONCORDANT, ID_COL]

    conc_prot = hl_prot.loc[hl_prot[ID_COL].isin(conc_ids), "log2_protein_hl"].dropna()
    conc_prot_median = conc_prot.median()
    print(f"\nConcordant log2 protein HL median: {conc_prot_median:.2f}")

    if te_df is not None:
        conc_te_all = te_df.loc[te_df[ID_COL].isin(conc_ids), "TE"].dropna()
        conc_te_median = conc_te_all.median()
        conc_te_sd = conc_te_all.std()
        te_threshold = conc_te_median - 0.5 * conc_te_sd
        print(f"Concordant TE: median={conc_te_median:.3f}, SD={conc_te_sd:.3f}, "
              f"threshold={te_threshold:.3f}")
    else:
        te_threshold = None

    # mRNA HL screen threshold: concordant median - 1 SD
    if hl_mrna is not None and "log2_mrna_hl_all" in hl_mrna.columns:
        conc_mrna = hl_mrna.loc[hl_mrna[ID_COL].isin(conc_ids),
                                "log2_mrna_hl_all"].dropna()
        conc_mrna_median = conc_mrna.median()
        conc_mrna_sd = conc_mrna.std()
        mrna_threshold = conc_mrna_median - 1.0 * conc_mrna_sd
        print(f"Concordant log2 mRNA HL: median={conc_mrna_median:.3f}, "
              f"SD={conc_mrna_sd:.3f}, screen threshold={mrna_threshold:.3f}")
    else:
        mrna_threshold = None

    if mrna_threshold is not None:
        base["mrna_unstable_flag"] = (
            base["log2_mrna_hl_all"] < mrna_threshold
        ).fillna(False)
    else:
        base["mrna_unstable_flag"] = False

    # Three-way tier assignment (priority: TB > PT > Unexplained)
    def assign_tier(row):
        if te_threshold is not None and pd.notna(row.get("TE")):
            if row["TE"] < te_threshold:
                return "Translational block"
        if pd.notna(row.get("log2_protein_hl")):
            if row["log2_protein_hl"] < conc_prot_median:
                return "Post-translational"
        return "Unexplained"

    base["mechanism_tier"] = base.apply(assign_tier, axis=1)

    tier_counts = base["mechanism_tier"].value_counts()
    tier_pct = (tier_counts / len(base) * 100).round(1)
    print("\nThree-way decomposition:")
    for tier, n in tier_counts.items():
        print(f"{tier:25s}  {n:5,}  ({tier_pct[tier]:.1f}%)")

    # mRNA screen how many flagged, and distribution across tiers?
    n_flagged = base["mrna_unstable_flag"].sum()
    print(f"\nmRNA-unstable screen (log2 mRNA HL < concordant median - 1 SD):")
    print(f"{n_flagged:,} / {len(base):,} suppressed genes flagged "
          f"({n_flagged / len(base) * 100:.1f}%)")
    if n_flagged > 0:
        print(f"  Tier distribution of flagged genes:")
        for tier, n in base.loc[base["mrna_unstable_flag"],
                                 "mechanism_tier"].value_counts().items():
            print(f" {tier:25s}  {n}")

    # ------------------------------------------------------------------
    # Sensitivity: split Unexplained tier by data availability (a lot of gaps coming from lack of data)
    # ------------------------------------------------------------------
    section("Sensitivity: Unexplained tier by data coverage")

    unexp = base[base["mechanism_tier"] == "Unexplained"].copy()
    unexp["has_protein_hl"] = unexp["log2_protein_hl"].notna()
    unexp["has_te"] = unexp["TE"].notna()

    n_unexp = len(unexp)
    n_no_phl = (~unexp["has_protein_hl"]).sum()
    n_has_phl = unexp["has_protein_hl"].sum()

    print(f"Unexplained genes: {n_unexp:,}")
    print(f" With protein HL data (truly unexplained): {n_has_phl:,} "
          f"({n_has_phl/n_unexp*100:.1f}%)")
    print(f"Without protein HL data (plausibly post-translational): "
          f"{n_no_phl:,} ({n_no_phl/n_unexp*100:.1f}%)")

    n_measured_pt = (base["mechanism_tier"] == "Post-translational").sum()
    n_measured_phl = base["log2_protein_hl"].notna().sum()
    if n_measured_phl > 0:
        phl_sub = base[base["log2_protein_hl"].notna()]
        pt_eligible = phl_sub[phl_sub["mechanism_tier"].isin(
            ["Post-translational", "Unexplained"])]
        if len(pt_eligible) > 0:
            pt_rate = (pt_eligible["mechanism_tier"] == "Post-translational").mean()
            projected_pt_from_missing = n_no_phl * pt_rate
            print(f"\nProjection (if missing protein HL behaved like measured):")
            print(f"  Rate of short protein HL among tested suppressed genes: "
                  f"{pt_rate:.1%}")
            print(f"Projected additional post-translational genes from "
                  f"unmeasured: {projected_pt_from_missing:.0f}")
            print(f"Projected total post-translational (upper bound): "
                  f"{n_measured_pt + projected_pt_from_missing:.0f} "
                  f"({(n_measured_pt + projected_pt_from_missing) / len(base) * 100:.1f}%)")

    if "ensembl_id" in profiles.columns:
        id_map = profiles[["gene_symbol", "ensembl_id"]].drop_duplicates("gene_symbol")
        base = base.merge(id_map, on="gene_symbol", how="left")
        base = base[["ensembl_id"] + [c for c in base.columns if c != "ensembl_id"]]

    base.to_csv(TAB_DIR / "three_way_decomposition.csv", index=False)
    print("\nSaved: three_way_decomposition.csv")
    print("missing ensembl_id:", base["ensembl_id"].isna().sum())

    tiers = [t for t in MECHANISM_COLORS if t in tier_counts.index]
    counts = [tier_counts[t] for t in tiers]
    colors = [MECHANISM_COLORS[t] for t in tiers]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].pie(counts, labels=tiers, colors=colors, autopct="%1.1f%%",
                startangle=140, pctdistance=0.8)
    axes[0].set_title(
        f"Mechanistic origin of RNA–protein suppression\n"
        f"(n={len(base):,} consistently suppressed genes)", fontsize=11)

    if te_df is not None:
        with_te = base[base["TE"].notna()]
        without_te = base[base["TE"].isna()]
        groups = {"With Ribo-seq TE": with_te, "Without Ribo-seq TE": without_te}
        bottoms = np.zeros(2)
        for tier in tiers:
            vals = [grp["mechanism_tier"].eq(tier).mean() * 100
                    for grp in groups.values()]
            axes[1].bar(range(2), vals, bottom=bottoms,
                        color=MECHANISM_COLORS[tier], label=tier)
            bottoms += np.array(vals)
        axes[1].set_xticks(range(2))
        axes[1].set_xticklabels(list(groups.keys()))
        axes[1].set_ylabel("% suppressed genes")
        axes[1].set_title("Mechanism assignment: with vs. without Ribo-seq coverage")
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "Ribo-seq TE not available",
                     ha="center", va="center", transform=axes[1].transAxes)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_three_way_pie.png", dpi=200, bbox_inches="tight")
    plt.close()

# ------------------------------------------------------------------
# Threshold sensitivity: categories fractions across a range of cutoffs
# ------------------------------------------------------------------
section("Threshold sensitivity")

te_sd_offsets = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
phl_percentiles = [25, 40, 50, 60]

conc_prot_vals = hl_prot.loc[
    hl_prot[ID_COL].isin(conc_ids), "log2_protein_hl"
].dropna()

sens_rows = []
for te_off in te_sd_offsets:
    te_thr = conc_te_median - te_off * conc_te_sd if te_df is not None else None
    for phl_pct in phl_percentiles:
        phl_thr = np.percentile(conc_prot_vals, phl_pct)

        def _assign(row, te_t=te_thr, phl_t=phl_thr):
            if te_t is not None and pd.notna(row.get("TE")) and row["TE"] < te_t:
                return "Translational block"
            if pd.notna(row.get("log2_protein_hl")) and row["log2_protein_hl"] < phl_t:
                return "Post-translational"
            return "Unexplained"

        tiers = base.apply(_assign, axis=1)
        counts = tiers.value_counts()
        n = len(base)
        sens_rows.append({
            "te_sd_offset": te_off,
            "phl_percentile": phl_pct,
            "te_threshold": te_thr,
            "phl_threshold": phl_thr,
            "pct_translational_block": counts.get("Translational block", 0) / n * 100,
            "pct_post_translational": counts.get("Post-translational", 0) / n * 100,
            "pct_unexplained": counts.get("Unexplained", 0) / n * 100,
        })

sens_df = pd.DataFrame(sens_rows)
print("\nTier fractions across threshold combinations:")
print(sens_df.to_string(index=False,
                        float_format=lambda x: f"{x:.2f}"))
sens_df.to_csv(TAB_DIR / "three_way_sensitivity.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5))
default_phl = 50
sens_default = sens_df[sens_df["phl_percentile"] == default_phl].sort_values("te_sd_offset")
x = sens_default["te_sd_offset"]
ax.plot(x, sens_default["pct_translational_block"],
        marker="o", color=MECHANISM_COLORS["Translational block"],
        label="Translational block", linewidth=2)
ax.plot(x, sens_default["pct_post_translational"],
        marker="o", color=MECHANISM_COLORS["Post-translational"],
        label="Post-translational", linewidth=2)
ax.plot(x, sens_default["pct_unexplained"],
        marker="o", color=MECHANISM_COLORS["Unexplained"],
        label="Unexplained", linewidth=2)
ax.axvline(0.5, color="black", linestyle="--", alpha=0.4,
           label="Default threshold (0.5 SD)")
ax.set_xlabel("TE threshold (SD below concordant median)")
ax.set_ylabel("% suppressed genes")
ax.set_title("Tier fraction sensitivity to TE threshold\n"
             f"(protein HL threshold fixed at concordant median, p{default_phl})",
             fontsize=11)
ax.legend(fontsize=9)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig_three_way_sensitivity.png",
            dpi=300, bbox_inches="tight")
plt.close()