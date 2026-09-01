"""
Another additon to 05 Analysis

Is the reproducible gene x tissue interaction found in the interaction script biology, or antibody
behaviour?

Design
------
Estimate the gene x tissue interaction independently on four sources and
correlate them cell by cell:

    HPA    protein (IHC, antibody-based)            <- the source in question
    PaxDb  integrated MS abundance, per organ       <- antibody-free
    GTEx   Jiang et al, 2020 MS protein medians     <- antibody-free
    RNA    tabula/brain pseudobulk rna_mean         <- positive control

"""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, kruskal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from src.config import EXT_DIR, ML_DIR, RES_DIR
from src.utils import section, balance_grid, interaction_effects, cross_platform_rho,split_half_interaction

OUT_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"

SEED = 42
N_PERM = 200
N_SPLITHALF = 50
MIN_TISSUES = 6       # a gene must be present in at least this many shared tissues
MIN_CELLS_WARN = 300  # warn if the balanced grid gets thinner than this

# PaxDb organ file -> ts_tissue
PAXDB_MAP = {
    "cerebral-cortex": "Cerebral cortex",
    "heart": "Heart",
    "kidney": "Kidney",
    "liver": "Liver",
    "lung": "Lung",
    "lymph_node": "Lymph Node",
    "pancreas": "Pancreas",
    "skin": "Skin",
    "spleen": "Spleen",
    "stomach": "Stomach",
    "testis": "Testis",
}

GTEX_MAP = {
    "Heart": "Heart",
    "Stomach": "Stomach",
    "Pancreas": "Pancreas",
    "Prostate": "Prostate",
    "Breast": "Mammary",
    "Brain Cerebellum": "Cerebellum",
    "Uterus": "Uterus",
    "Brain Cortex": "Cerebral cortex",
    "Muscle Skeletal": "Muscle",
    "Skin Unexpo": "Skin",
    "Spleen": "Spleen",
    "Small Intestine": "Small Intestine",
    "Liver": "Liver",
    "Lung": "Lung",
    "Testis": "Testis",
}
# ===================================================================
# Load HPA side
# ===================================================================
section("Load HPA (IHC) side")

obs = pd.read_csv(ML_DIR / "discordance_scores.csv")
print(f"discordance_scores.csv: {obs.shape}")

hpa_cell = (obs.groupby(["ensembl_id", "ts_tissue"])["protein_score"]
            .mean().rename("hpa").reset_index())
print(f"HPA gene x tissue cells: {len(hpa_cell):,} "
      f"({hpa_cell['ensembl_id'].nunique():,} genes x "
      f"{hpa_cell['ts_tissue'].nunique()} tissues)")


# ===================================================================
# Load
# ===================================================================
section("Load RNA positive control")

parquet_files = sorted(ML_DIR.glob("df_ml_v4_*.parquet"))
if not parquet_files:
    raise FileNotFoundError("no df_ml_v4_*.parquet in results/ml")
dfm = pd.read_parquet(parquet_files[-1], columns=["ensembl_id", "ts_tissue",
                                                  "gene_symbol", "rna_mean"])
print(f"Loaded: {parquet_files[-1].name}")
dfm["rna_log"] = np.log1p(dfm["rna_mean"])
rna_cell = (dfm.groupby(["ensembl_id", "ts_tissue"])["rna_log"]
            .mean().rename("rna").reset_index())
sym_map = dfm.drop_duplicates("gene_symbol").set_index("gene_symbol")["ensembl_id"]
print(f"RNA gene x tissue cells: {len(rna_cell):,}")


# ===================================================================
# Load PaxDb
# ===================================================================
section("Load PaxDb (antibody-free MS)")

ensp_map_path = EXT_DIR / "ensp_to_ensg_biomart.txt"
emap = pd.read_csv(ensp_map_path, sep="\t")
emap = emap.dropna(subset=["Protein stable ID"])
ensp2ensg = dict(zip(emap["Protein stable ID"], emap["Gene stable ID"]))
print(f"ENSP -> ENSG map: {len(ensp2ensg):,} entries")

pax_rows = []
for fname, tissue in PAXDB_MAP.items():
    path = EXT_DIR / "paxdb" / f"{fname}.txt"
    if not path.exists():
        print(f"[missing] {path.name}")
        continue
    p = pd.read_csv(path, sep="\t", comment="#", header=None,
                    names=["gene_name", "string_external_id", "abundance"])
    p["ensp"] = p["string_external_id"].astype(str).str.split(".").str[-1]
    p["ensembl_id"] = p["ensp"].map(ensp2ensg)
    # fall back to gene symbol for ENSPs missing from the biomart export
    miss = p["ensembl_id"].isna()
    p.loc[miss, "ensembl_id"] = p.loc[miss, "gene_name"].map(sym_map)
    p = p.dropna(subset=["ensembl_id"])
    p = p[p["abundance"] > 0]
    p["paxdb"] = np.log10(p["abundance"])
    p = (p.groupby("ensembl_id")["paxdb"].median().reset_index())
    p["ts_tissue"] = tissue
    pax_rows.append(p)
    print(f"{tissue:<18s} {len(p):>6,} genes  "
          f"(mapped {(~miss).sum() / max(len(miss), 1):.0%} via ENSP)")

pax_cell = pd.concat(pax_rows, ignore_index=True) if pax_rows else None


# ===================================================================
# Load GTEx
# ===================================================================
section("Load GTEx (antibody-free MS)")

gt = pd.read_csv(EXT_DIR / "gtex_protein_tissue_median.csv")
gt = gt.rename(columns={gt.columns[0]: "ensembl_id"})
gt["ensembl_id"] = gt["ensembl_id"].astype(str).str.split(".").str[0]
if "Heart Atrial" in gt.columns and "Heart Ventricle" in gt.columns:
    gt["Heart"] = gt[["Heart Atrial", "Heart Ventricle"]].median(axis=1)

use_cols = [c for c in GTEX_MAP if c in gt.columns]
print(f"GTEx tissues usable: {len(use_cols)}")
gtex_cell = (gt[["ensembl_id"] + use_cols]
             .melt(id_vars="ensembl_id", var_name="gtex_tissue", value_name="gtex")
             .dropna())
gtex_cell["ts_tissue"] = gtex_cell["gtex_tissue"].map(GTEX_MAP)
gtex_cell = (gtex_cell.groupby(["ensembl_id", "ts_tissue"])["gtex"]
             .median().reset_index())
print(f"GTEx gene x tissue cells: {len(gtex_cell):,}")


# ===================================================================
# Balance the grid and decompose each platform on it
# ===================================================================
section("Build shared grid")

frames = {"HPA": hpa_cell.rename(columns={"hpa": "v"}),
          "RNA": rna_cell.rename(columns={"rna": "v"}),
          "GTEx": gtex_cell.rename(columns={"gtex": "v"})}
if pax_cell is not None:
    frames["PaxDb"] = pax_cell.rename(columns={"paxdb": "v"})

frames, shared_genes, shared_tissues = balance_grid(frames)
n_cells_min = min(len(d) for d in frames.values())
print(f"\nGrid: {len(shared_genes):,} genes x {len(shared_tissues)} tissues")
print(f"Smallest platform has {n_cells_min:,} cells")
if n_cells_min < MIN_CELLS_WARN:
    print("WARNING: grid is thin. Treat correlations as indicative only")

effects = {}
for name, d in frames.items():
    e = interaction_effects(d, "v")
    effects[name] = e[["ensembl_id", "ts_tissue", "inter"]]
    print(f"{name:<8s} interaction SD = {e['inter'].std():.4f}  "
          f"n_cells = {len(e):,}")


# ===================================================================
# Cross-platform correlation of interaction effects
# ===================================================================
section("Cross-platform interaction agreement")

rows = []
for a, b in combinations(effects.keys(), 2):
    r = cross_platform_rho(effects[a], effects[b], a, b)
    if r is None:
        print(f"  {a} vs {b}: too few shared cells")
        continue
    rows.append(r)
    print(f"  {a:<6s} vs {b:<6s}  rho={r['spearman_rho']:+.3f}  "
          f"null={r['null_mean']:+.3f}+/-{r['null_sd']:.3f}  "
          f"p={r['p_perm']:.4f}  n={r['n_cells']:,}")

cross_df = pd.DataFrame(rows)
cross_df.to_csv(OUT_DIR / "05e_cross_platform_interaction.csv", index=False)

section("Reliability")

r_sh, sb, n_sh = split_half_interaction(
    obs[obs["ts_tissue"].isin(shared_tissues)
        & obs["ensembl_id"].isin(shared_genes)], "protein_score")
print(f"HPA interaction split-half r = {r_sh:+.3f}  "
      f"Spearman-Brown = {sb:+.3f}  (n ~ {n_sh:,} cells)")

if not cross_df.empty and np.isfinite(sb) and sb > 0:
    for _, r in cross_df.iterrows():
        if "HPA" not in (r["platform_a"], r["platform_b"]):
            continue
        floor = r["spearman_rho"] / np.sqrt(sb)
        print(f"{r['platform_a']} vs {r['platform_b']}: observed "
              f"rho={r['spearman_rho']:+.3f}, disattenuated for HPA "
              f"reliability only >= {floor:+.3f}")
    print("\n(Correcting for one side's reliability gives a LOWER bound on the")
    print(" true correlation, since the other platform's reliability is <= 1.)")


# ===================================================================
# Per-class split-half reliability
# ===================================================================
section("Per-class interaction reliability")

prof_path = ML_DIR / "gene_discordance_profiles.csv"
class_rows = []
if prof_path.exists():
    prof = pd.read_csv(prof_path)
    g2c = prof.set_index("ensembl_id")["gene_class"]
    print(f"{'class':<26s}{'split-half r':>14s}{'Spearman-Brown':>16s}{'n_genes':>9s}")
    for cls in ["consistently_concordant", "variable", "consistently_suppressed"]:
        genes_c = g2c[g2c == cls].index
        r_c, sb_c, n_c = split_half_interaction(obs, "protein_score",
                                                subset_genes=set(genes_c))
        class_rows.append({"gene_class": cls, "split_half_r": r_c,
                           "spearman_brown": sb_c, "n_genes": len(genes_c),
                           "n_cells": n_c})
        print(f"  {cls:<26s}{r_c:>+14.3f}{sb_c:>+16.3f}{len(genes_c):>9,}")
    pd.DataFrame(class_rows).to_csv(OUT_DIR / "05e_class_reliability.csv",
                                    index=False)
else:
    print("gene_discordance_profiles.csv not found -- skipping")


# ===================================================================
# Does interaction magnitude track antibody quality?
# ===================================================================
section("Interaction magnitude vs antibody Reliability")

if "Reliability" in obs.columns:
    src = obs
elif parquet_files:
    src = pd.read_parquet(parquet_files[-1],
                          columns=["ensembl_id", "ts_tissue", "ts_cell_type",
                                   "protein_score", "Reliability"])
else:
    src = None

if src is not None and "Reliability" in src.columns:
    hpa_int = effects["HPA"].set_index(["ensembl_id", "ts_tissue"])["inter"]
    rel = (src.groupby(["ensembl_id", "ts_tissue"])["Reliability"]
           .agg(lambda s: s.mode().iat[0] if len(s.mode()) else np.nan))
    j = pd.DataFrame({"inter": hpa_int}).join(rel.rename("Reliability")).dropna()
    j["abs_inter"] = j["inter"].abs()
    groups = [g["abs_inter"].values for _, g in j.groupby("Reliability")]
    ab_rows = []
    for name, g in j.groupby("Reliability"):
        ab_rows.append({"reliability": name, "n_cells": len(g),
                        "mean_abs_interaction": float(g["abs_inter"].mean()),
                        "median_abs_interaction": float(g["abs_inter"].median())})
        print(f"  {name:<12s} n={len(g):>7,}  "
              f"mean |interaction| = {g['abs_inter'].mean():.4f}")
    if len(groups) > 1:
        H, p = kruskal(*groups)
        print(f"\n  Kruskal-Wallis H={H:.1f}  p={p:.3g}")
    pd.DataFrame(ab_rows).to_csv(OUT_DIR / "05e_interaction_vs_antibody.csv",
                                 index=False)
else:
    print("Reliability column unavailable -skipping")


# ===================================================================
# Write the aligned per-cell interaction table
# ===================================================================
section("Per-cell interaction table")

cells = effects["HPA"].rename(columns={"inter": "inter_HPA"})
for name in effects:
    if name == "HPA":
        continue
    cells = cells.merge(
        effects[name].rename(columns={"inter": f"inter_{name}"}),
        on=["ensembl_id", "ts_tissue"], how="left")

sym = dfm.drop_duplicates("ensembl_id").set_index("ensembl_id")["gene_symbol"]
cells.insert(1, "gene_symbol", cells["ensembl_id"].map(sym))
cells["abs_inter_HPA"] = cells["inter_HPA"].abs()
cells = cells.sort_values("abs_inter_HPA", ascending=False)
cells.to_csv(OUT_DIR / "05e_interaction_cells.csv", index=False)
print(f"Saved {len(cells):,} cells. Top gene x tissue interactions (HPA):")
print(cells.head(15).to_string(index=False))


# ===================================================================
# Does agreement concentrate in the strong interactions?
# ===================================================================
section("Agreement vs interaction magnitude")

mm = effects["HPA"].rename(columns={"inter": "inter_HPA"})
other_names = [n for n in effects if n != "HPA"]
for name in other_names:
    mm = mm.merge(effects[name].rename(columns={"inter": f"inter_{name}"}),
                  on=["ensembl_id", "ts_tissue"], how="inner")
mm["absH"] = mm["inter_HPA"].abs()

tie_frac = 1.0 - mm["inter_HPA"].nunique() / len(mm)
print(f"Tied inter_HPA values: {tie_frac:.1%} of {len(mm):,} cells\n")

mag_rows = []
FRACS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
for frac in FRACS:
    k = max(int(len(mm) * frac), 50)
    g = mm.nlargest(k, "absH")
    for name in other_names:
        col = f"inter_{name}"
        rho = spearmanr(g["inter_HPA"], g[col]).statistic
        nz = g[(g["inter_HPA"] != 0) & (g[col] != 0)]
        conc = float((np.sign(nz["inter_HPA"]) == np.sign(nz[col])).mean())
        mag_rows.append({"top_fraction": frac, "n_cells": len(g),
                         "platform": name, "spearman_rho": float(rho),
                         "sign_concordance": conc})

mag_df = pd.DataFrame(mag_rows)
mag_df.to_csv(OUT_DIR / "05e_agreement_by_magnitude.csv", index=False)

print(f"{'top %':>7s} {'n':>8s}  " + "  ".join(f"{n:>18s}" for n in other_names))
for frac in FRACS:
    sub = mag_df[mag_df["top_fraction"] == frac].set_index("platform")
    cells = int(sub["n_cells"].iloc[0])
    line = f"{frac * 100:6.0f}% {cells:8,}  "
    line += "  ".join(
        f"rho={sub.loc[n, 'spearman_rho']:+.3f}/{sub.loc[n, 'sign_concordance']:.0%}"
        for n in other_names)
    print(line)

# ===================================================================
# Figures
# ===================================================================
section("Figures")

if not cross_df.empty:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    lab = cross_df["platform_a"] + " vs " + cross_df["platform_b"]
    ypos = np.arange(len(cross_df))
    colors = ["#228833" if "HPA" in a else "#4477aa"
              for a in lab]
    ax1.barh(ypos, cross_df["spearman_rho"], color=colors)
    ax1.errorbar(cross_df["null_mean"], ypos, xerr=2 * cross_df["null_sd"],
                 fmt="|", color="black", capsize=3, label="permutation null +/-2SD")
    ax1.set_yticks(ypos); ax1.set_yticklabels(lab, fontsize=9)
    ax1.invert_yaxis()
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_xlabel("Spearman rho of gene x tissue interaction effects")
    ax1.set_title("Do platforms agree on the interaction?")
    ax1.legend(fontsize=8)

    best = None
    for _, r in cross_df.iterrows():
        if "HPA" in (r["platform_a"], r["platform_b"]) and (
                best is None or abs(r["spearman_rho"]) > abs(best["spearman_rho"])):
            best = r
    if best is not None:
        other = best["platform_b"] if best["platform_a"] == "HPA" else best["platform_a"]
        m = effects["HPA"].merge(effects[other], on=["ensembl_id", "ts_tissue"],
                                 suffixes=("_hpa", "_oth"))
        ax2.hexbin(m["inter_hpa"], m["inter_oth"], gridsize=45, cmap="Blues",
                   mincnt=1)
        ax2.axhline(0, color="gray", lw=0.6); ax2.axvline(0, color="gray", lw=0.6)
        ax2.set_xlabel("HPA interaction effect")
        ax2.set_ylabel(f"{other} interaction effect")
        ax2.set_title(f"HPA vs {other}  (rho={best['spearman_rho']:+.3f}, "
                      f"n={best['n_cells']:,})")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05e_cross_platform.png", dpi=300)
    plt.close()

if not mag_df.empty:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name in other_names:
        sub = mag_df[mag_df["platform"] == name].sort_values("top_fraction")
        ax1.plot(sub["top_fraction"] * 100, sub["spearman_rho"], "o-", label=name)
        ax2.plot(sub["top_fraction"] * 100, sub["sign_concordance"], "o-",
                 label=name)
    ax1.set_xscale("log"); ax2.set_xscale("log")
    ax1.set_xlabel("top % of cells by |HPA interaction|")
    ax2.set_xlabel("top % of cells by |HPA interaction|")
    ax1.set_ylabel("Spearman rho with HPA")
    ax2.set_ylabel("sign concordance with HPA")
    ax2.axhline(0.5, color="black", ls="--", lw=0.8)
    ax1.set_title("Agreement concentrates where HPA has resolution")
    ax2.set_title("Direction agreement (tie- and scale-free)")
    ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05e_agreement_by_magnitude.png", dpi=300)
    plt.close()

if class_rows:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    cr = pd.DataFrame(class_rows)
    ax.bar(cr["gene_class"], cr["spearman_brown"], color="#4477aa")
    ax.set_ylabel("Spearman-Brown reliability of interaction")
    ax.set_title("Is 'variable' genes' high GxT share reproducible,\n"
                 "or selection plus noise?")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_05e_class_reliability.png", dpi=300)
    plt.close()

print(f"Figures saved to {FIG_DIR}")


# ===================================================================
# SUMMARY
# ===================================================================
section("SUMMARY")

print(f"Grid: {len(shared_genes):,} genes x {len(shared_tissues)} tissues")
print(f"HPA interaction reliability (upper bound): SB = {sb:+.3f}\n")

def _pair(r):
    return {r["platform_a"], r["platform_b"]}


if not cross_df.empty:
    hpa_ms = cross_df[cross_df.apply(
        lambda r: "HPA" in _pair(r) and bool(_pair(r) & {"PaxDb", "GTEx"}),
        axis=1)]
    ms_ms = cross_df[cross_df.apply(
        lambda r: _pair(r) == {"PaxDb", "GTEx"}, axis=1)]
    hpa_rna = cross_df[cross_df.apply(
        lambda r: _pair(r) == {"HPA", "RNA"}, axis=1)]

    if len(hpa_ms):
        print(f"HPA vs MS rho = {hpa_ms['spearman_rho'].mean():+.3f}  "
              f"<- is the interaction antibody-free?")
    if len(ms_ms):
        print(f"PaxDb vs GTEx rho = {ms_ms['spearman_rho'].iloc[0]:+.3f}  "
              f"<- reference ceiling: two MS platforms on the same question")
    if len(hpa_rna):
        print(f"HPA vs RNA rho = {hpa_rna['spearman_rho'].iloc[0]:+.3f}  "
              f"<- positive control, same rows as HPA")

