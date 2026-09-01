"""
Drug target enrichment and disease association analysis by discordance class.
"""

import sys
import warnings
from pathlib import Path
import pandas as pd
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXT_DIR, ML_DIR, RES_DIR, DATA_DIR
from src.utils import section, fisher_or_ci

FIG_DIR = RES_DIR / "figures"
OUT_DIR = RES_DIR / "tables"

CLASS_CONCORDANT = "consistently_concordant"
CLASS_SUPPRESSED = "consistently_suppressed"
CLASS_VARIABLE = "variable"
CLASS_ORDER = [CLASS_CONCORDANT, CLASS_VARIABLE, CLASS_SUPPRESSED]
CLASS_COLORS = {
    CLASS_CONCORDANT: "#2196F3",
    CLASS_VARIABLE:   "#FF9800",
    CLASS_SUPPRESSED: "#F44336",
}
DROP_SECRETED_SUPPRESSED = False
# ============================================================================
# Load gene classifications
# ============================================================================
section("Load gene classes")

profiles = pd.read_csv(ML_DIR / "gene_discordance_profiles.csv")
if DROP_SECRETED_SUPPRESSED:
    list_g = pd.read_csv(DATA_DIR / "list_secreted_suppressed.csv")["ensembl_id"].tolist()
    profiles = profiles[~profiles["ensembl_id"].isin(list_g)]


print(f"Profiles: {len(profiles):,} genes")
print(f"Classes: {profiles['gene_class'].value_counts().to_dict()}")

profiles = profiles[profiles["gene_class"].isin(CLASS_ORDER)].copy()
print(f"After filtering to main classes: {len(profiles):,}")


# ============================================================================
# Build UniProt -> ENSG and ENSG -> symbol maps
# ============================================================================
section("Build ID mapping")

uniprot_to_ensg = {}
ensg_to_symbol  = {}

UNIPROT_MAP = EXT_DIR / "ensembl_uniprot_map.tsv"
if UNIPROT_MAP.exists():
    umap = pd.read_csv(UNIPROT_MAP, sep="\t", low_memory=False)
    umap.columns = [c.lower().strip() for c in umap.columns]
    print(f"UniProt map columns: {list(umap.columns)}")
    ensg_c = next((c for c in umap.columns if "ensembl" in c or "gene stable" in c), None)
    uniprot_c = next((c for c in umap.columns if "uniprot" in c or "swiss" in c), None)
    symbol_c = next((c for c in umap.columns if "symbol" in c or "hgnc" in c), None)
    if ensg_c and uniprot_c:
        for _, r in umap.dropna(subset=[ensg_c, uniprot_c]).iterrows():
            uid  = str(r[uniprot_c]).strip()
            ensg = str(r[ensg_c]).split(".")[0]
            uniprot_to_ensg[uid] = ensg
            if symbol_c and pd.notna(r.get(symbol_c)):
                ensg_to_symbol[ensg] = r[symbol_c]
        print(f"UniProt -> ENSG: {len(uniprot_to_ensg):,} entries")
    else:
        print(f"Could not find columns in {UNIPROT_MAP.name}: {list(umap.columns)}")
else:
    print(f"{UNIPROT_MAP.name} not found will use gene name fallback")

profiles["gene_symbol"] = profiles["ensembl_id"].map(ensg_to_symbol)


# ============================================================================
# Load ChEMBL drug targets
# ============================================================================
section("Load ChEMBL targets")

CHEMBL_PATH = EXT_DIR / "chembl_uniprot_mapping.txt"
drug_ensg = set()

if not CHEMBL_PATH.exists():
    raise FileNotFoundError("Chembl file is not found.")
else:
    chembl = pd.read_csv(CHEMBL_PATH, sep="\t", header=None,
                         low_memory=False, on_bad_lines="skip")
    print(f"\nShape: {chembl.shape}")

    col_names = ["uniprot", "chembl_id", "name", "target_type"]
    chembl.columns = col_names[:len(chembl.columns)]

    chembl = chembl[chembl["target_type"].astype(str).str.upper() == "SINGLE PROTEIN"]
    print(f"After SINGLE PROTEIN filter: {len(chembl):,}")
    chembl["uniprot"] = chembl["uniprot"].astype(str).str.strip()


    chembl["ensembl_id"] = chembl["uniprot"].map(uniprot_to_ensg)
    matched = chembl["ensembl_id"].notna().sum()
    print(f"Matched via UniProt: {matched:,} / {len(chembl):,}")

    drug_ensg = set(chembl["ensembl_id"].dropna())
    print(f"Drug target ENSG set: {len(drug_ensg):,}")

    chembl[chembl["ensembl_id"].notna()].to_csv(
        OUT_DIR / "chembl_matched_targets.csv", index=False)


# ============================================================================
# Load DGIdb drug-gene interactions
# ============================================================================
section("Load DGIdb interactions")

DGIDB_PATH = EXT_DIR / "interactions.tsv"
dgidb_ensg = set()

if not DGIDB_PATH.exists():
    raise FileNotFoundError(f"MISSING: {DGIDB_PATH.name}")
else:
    dgi = pd.read_csv(DGIDB_PATH, sep="\t", low_memory=False)
    print(f"DGIdb interactions: {len(dgi):,}")
    print(f"Columns: {list(dgi.columns)}")

    sym_to_ensg = {v.upper(): k for k, v in ensg_to_symbol.items()}
    dgi["ensembl_id"] = dgi["gene_name"].astype(str).str.upper().str.strip().map(sym_to_ensg)
    matched = dgi["ensembl_id"].notna().sum()
    print(f"Matched to ENSG: {matched:,} / {len(dgi):,}")

    DGIDB_SCORE_THRESH = 0.5
    dgi_filt = dgi[dgi["interaction_score"].astype(float) >= DGIDB_SCORE_THRESH]
    print(f"DGIdb after score >= {DGIDB_SCORE_THRESH}: {len(dgi_filt):,}")
    dgidb_ensg = set(dgi_filt["ensembl_id"].dropna())
    print(f"DGIdb unique gene targets: {len(dgidb_ensg):,}")

    if "approved" in dgi.columns:
        approved = dgi[dgi["approved"].astype(str).str.upper() == "TRUE"]
        dgidb_approved_ensg = set(approved["ensembl_id"].dropna())
        print(f"  of which approved-drug targets: {len(dgidb_approved_ensg):,}")

    if "interaction_type" in dgi.columns:
        print(f"Interaction types: {dgi['interaction_type'].value_counts().head(10).to_dict()}")

    # Save matched
    dgi[dgi["ensembl_id"].notna()].to_csv(
        OUT_DIR / "dgidb_matched_targets.csv", index=False)
    print("Saved: dgidb_matched_targets.csv")


# Merge both sources
drug_ensg_combined = drug_ensg | dgidb_ensg
print(f"\nCombined drug targets (ChEMBL ∪ DGIdb): {len(drug_ensg_combined):,}")
print(f"ChEMBL only: {len(drug_ensg - dgidb_ensg):,}")
print(f"DGIdb only: {len(dgidb_ensg - drug_ensg):,}")
print(f"Overlap: {len(drug_ensg & dgidb_ensg):,}")

# ============================================================================
# Fisher enrichment
# ============================================================================
section("Drug target enrichment")

profiles["is_drug_target"] = profiles["ensembl_id"].isin(drug_ensg_combined)
profiles["is_chembl_target"] = profiles["ensembl_id"].isin(drug_ensg)
profiles["is_dgidb_target"] = profiles["ensembl_id"].isin(dgidb_ensg)
classes_present = [c for c in CLASS_ORDER if c in profiles["gene_class"].values]

target_sets = {
    "ChEMBL": drug_ensg,
    "DGIdb_filtered": dgidb_ensg,
    "DGIdb_approved": dgidb_approved_ensg,
    "combined": drug_ensg | dgidb_ensg,
}

rows = []
for source, tset in target_sets.items():
    profiles[f"is_{source}"] = profiles["ensembl_id"].isin(tset)
    for cls in classes_present:
        in_c = profiles["gene_class"] == cls
        a = (in_c & profiles[f"is_{source}"]).sum()
        b = (~in_c & profiles[f"is_{source}"]).sum()
        c = (in_c & ~profiles[f"is_{source}"]).sum()
        d = (~in_c & ~profiles[f"is_{source}"]).sum()
        n = int(in_c.sum())
        pct = a/n*100 if n else 0
        or_v, ci_lo, ci_hi, p = fisher_or_ci(a, b, c, d)
        rows.append(dict(source=source, gene_class=cls, n_class=n,
                         n_targets=int(a), pct=round(pct,2),
                         OR=round(or_v,3), ci_lo=round(ci_lo,3),
                         ci_hi=round(ci_hi,3), p=p))

enrich_df = pd.DataFrame(rows)
_, enrich_df["q_fdr"], _, _ = multipletests(enrich_df["p"], method="fdr_bh")
print("\nSource enrichment direction:")
for _, r in enrich_df.iterrows():
    direction = "ENRICHED" if r["OR"] > 1 else "DEPLETED"
    sig = "***" if r["q_fdr"] < 0.001 else ("*" if r["q_fdr"] < 0.05 else "ns")
    print(f"{r['source']:20s}  {r['gene_class']:30s}  OR={r['OR']:.3f}  {direction}  {sig}")


enrich_df.to_csv(OUT_DIR / "drug_enrichment_by_class.csv", index=False)

# ============================================================================
# Figure A: forest plot + bar chart
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, max(4, len(classes_present)+2)))

for i, row in enumerate(enrich_df.itertuples()):
    col = CLASS_COLORS.get(row.gene_class, "gray")
    ax1.plot([row.ci_lo, row.ci_hi], [i, i], color=col, lw=2.5, alpha=0.8)
    ax1.scatter([row.OR], [i], color=col, s=100, zorder=3)
    sig = "**" if row.q_fdr<0.01 else ("*" if row.q_fdr<0.05 else "ns")
    ax1.text(row.ci_hi*1.08, i, sig, va="center", fontsize=10)

ax1.axvline(1.0, color="black", lw=0.8, linestyle="--")
ax1.set_xscale("log")
ax1.set_yticks(range(len(enrich_df)))
ax1.set_yticklabels(
    [f"{r.gene_class.replace('consistently_','')}\n(n={r.n_class:,}, {r.pct:.1f}%)"
     for r in enrich_df.itertuples()], fontsize=9)
ax1.set_xlabel("Odds ratio (log scale)")
ax1.set_title("Drug target enrichment\n(ChEMBL human single proteins)")
ax1.grid(axis="x", alpha=0.3, linestyle=":")

bars = ax2.bar(range(len(enrich_df)), enrich_df["pct"],
               color=[CLASS_COLORS.get(c,"gray") for c in enrich_df["gene_class"]],
               edgecolor="white", width=0.6)
ax2.set_xticks(range(len(enrich_df)))
ax2.set_xticklabels([c.replace("consistently_","") for c in enrich_df["gene_class"]],
                    rotation=20, ha="right")
ax2.set_ylabel("% ChEMBL drug targets")
ax2.set_title("Drug target prevalence per class")
for bar, val in zip(bars, enrich_df["pct"]):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f"{val:.1f}%", ha="center", fontsize=9)

plt.suptitle(
    "Drug targets enriched among variable genes; depleted among concordant",
    fontsize=10, y=1.01)
plt.tight_layout()
fig.savefig(FIG_DIR/"fig_drug_enrichment.png", dpi=200, bbox_inches="tight")
plt.close()


# ============================================================================
# Figure B: biomarker class check
# ============================================================================
CLINICAL_BIOMARKERS = {
    "ERBB2","ESR1","PGR","MKI67","TP53","EGFR","ALK","ROS1","MET","KRAS",
    "AR","AFP","CEA","CA125","CA199","CD274","PDCD1","IDH1","IDH2",
    "PCSK9","LDLR","APOB","TNNI3","SNCA","MAPT","TREM2","CRP","IL6","VEGFA",
}

if "gene_symbol" in profiles.columns:
    bm = profiles[profiles["gene_symbol"].isin(CLINICAL_BIOMARKERS)].copy()
    print(f"\nBiomarkers in atlas: {len(bm)} / {len(CLINICAL_BIOMARKERS)}")
    print(f"Class distribution: {bm['gene_class'].value_counts().to_dict()}")

    supp_bm = bm[bm["gene_class"] == CLASS_SUPPRESSED]
    if len(supp_bm) > 0:
        print(f"\n⚠ Suppressed biomarkers: {len(supp_bm)}")
        print(supp_bm[["gene_symbol","gene_class"]].to_string(index=False))

    if "mean_rna_rank" in profiles.columns and "protein_confidence" in profiles.columns:
        fig, ax = plt.subplots(figsize=(9, 6))

        for cls in classes_present:
            sub = profiles[profiles["gene_class"] == cls]
            ax.scatter(sub["mean_rna_rank"], sub["protein_confidence"],
                       alpha=0.05, s=4, c=CLASS_COLORS.get(cls,"gray"), rasterized=True)

        for cls in classes_present:
            sub = bm[bm["gene_class"] == cls]
            if len(sub) == 0:
                continue
            ax.scatter(sub["mean_rna_rank"], sub["protein_confidence"],
                       s=90, c=CLASS_COLORS.get(cls,"gray"),
                       edgecolors="black", lw=0.8, zorder=5,
                       label=f"{cls.replace('consistently_','')} (n={len(sub)})")
            for _, r in sub.iterrows():
                if pd.notna(r.get("gene_symbol")):
                    ax.annotate(r["gene_symbol"],
                                xy=(r["mean_rna_rank"], r["protein_confidence"]),
                                xytext=(4,4), textcoords="offset points",
                                fontsize=7, alpha=0.9)

        ax.axhline(0.5, color="gray", lw=0.6, linestyle=":")
        ax.axvline(0.70, color="gray", lw=0.6, linestyle=":")
        ax.set_xlabel("Mean RNA rank")
        ax.set_ylabel("Protein confidence score")
        ax.set_title("Clinical biomarkers in RNA–protein concordance landscape")
        ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(FIG_DIR/"fig_biomarker_class.png", dpi=200, bbox_inches="tight")
        plt.close()


# ============================================================================
# OpenTargets (optional)
# ============================================================================
section("OpenTargets (optional)")

ot_file = (EXT_DIR / "targets" / "targets_master.parquet")

if not ot_file:
    print("No OpenTargets parquet files, skipping.")
else:
        try:
            ot = pd.read_parquet(ot_file)

            # Clinical-precedent buckets in Open Targets tractability `id` field
            CLINICAL = {"Approved Drug", "Advanced Clinical", "Phase 1 Clinical"}


            def _flags(tract):
                if tract is None or len(tract) == 0:
                    return pd.Series({"ot_clin_sm": 0, "ot_clin_ab": 0,
                                      "ot_clin_pr": 0, "ot_clin_any": 0})
                sm = ab = pr = 0
                for d in tract:
                    if not isinstance(d, dict) or not bool(d.get("value", False)):
                        continue
                    if d.get("id") in CLINICAL:
                        mod = d.get("modality")
                        if mod == "SM":
                            sm = 1
                        elif mod == "AB":
                            ab = 1
                        elif mod == "PR":
                            pr = 1
                return pd.Series({"ot_clin_sm": sm, "ot_clin_ab": ab,
                                  "ot_clin_pr": pr, "ot_clin_any": max(sm, ab, pr)})


            flags = ot["tractability"].apply(_flags)
            ot = pd.concat([ot[["ensembl_id"]], flags], axis=1).drop_duplicates("ensembl_id")

            prof_ot = profiles.merge(ot, on="ensembl_id", how="left")
            flag_cols = ["ot_clin_pr", "ot_clin_sm", "ot_clin_ab", "ot_clin_any"]
            prof_ot[flag_cols] = prof_ot[flag_cols].fillna(0).astype(int)

            print("Open Targets tractability by class (% of genes):")
            for cls in classes_present:
                sub = prof_ot[prof_ot["gene_class"] == cls]
                print(f"  {cls:28s} "
                      f"any={sub['ot_clin_pr'].mean() * 100:5.1f}%  "
                      f"clinical={sub['ot_clin_any'].mean() * 100:5.1f}%  "
                      f"(n={len(sub)})")

            # Per-class enrichment for clinical tractability, same OR machinery as ChEMBL/DGIdb
            print("\nClinical-tractability enrichment (class vs rest):")
            target_set = set(prof_ot.loc[prof_ot["ot_clin_any"] == 1, "ensembl_id"])
            for cls in classes_present:
                print(cls)
                in_cls = prof_ot["gene_class"] == cls
                a = (in_cls & prof_ot["ot_clin_any"].astype(bool)).sum()
                b = (in_cls & ~prof_ot["ot_clin_any"].astype(bool)).sum()
                c = (~in_cls & prof_ot["ot_clin_any"].astype(bool)).sum()
                d = (~in_cls & ~prof_ot["ot_clin_any"].astype(bool)).sum()
                or_, ci_lo, ci_hi, p_ = fisher_or_ci(a, b, c, d)
                print(f"  {cls:28s} OR={or_:.3f} CI=({ci_lo, ci_hi})  p={p_:.2e}  (targets in class={a})")

            (prof_ot[(prof_ot["gene_class"] == CLASS_SUPPRESSED) &
                     (prof_ot["ot_clin_any"] == 1)]
             .to_csv(OUT_DIR / "suppressed_clinical_tractable_genes.csv", index=False))
            print("Saved: suppressed_clinical_tractable_genes.csv")
        except Exception as e:
            print(f"OpenTargets error: {e}")

