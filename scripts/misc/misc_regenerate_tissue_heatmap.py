"""
misc_regenerate_tissue_heatmap.py

Regenerates fig_tissue_heatmap_paired.png from saved CSVs.
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.config import ML_DIR, RES_DIR

FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_TOP_FEATURES = 15

# ---------------------------------------------------------------------------
# Short display labels
# ---------------------------------------------------------------------------
FEATURE_LABELS = {
    "rna_rank": "RNA rank",
    "mirna_site_density": "miRNA site density",
    "Transcript count": "Transcript count",
    "complex_size_max": "Complex size (max)",
    "complex_size_mean": "Complex size (mean)",
    "cai": "CAI",
    "n_compartments": "N compartments",
    "exon_count": "Exon count",
    "nterm_hydro_mean_1_25": "N-term hydrophobicity",
    "is_nuclear": "Nuclear",
    "utr5_gc": "5′UTR GC",
    "utr3_gc": "3′UTR GC",
    "n_conserved_mirna_sites": "miRNA sites (n)",
    "utr5_length": "5′UTR length",
    "charged_fraction": "Charged fraction",
    "cysteine_fraction": "Cys fraction",
    "mol_weight_kDa": "Mol weight (kDa)",
    "manual_gc_content": "GC content",
    "is_mitochondrial": "Mitochondrial",
    "protein_length": "Protein length",
    "utr3_to_cds_ratio": "3′UTR/CDS ratio",
    "Transcript length (including UTRs and CDS)": "Transcript length",
    "hydrophobicity": "Hydrophobicity",
    "tm_helix_count_proxy": "TM helices (n)",
    "tm_fraction": "TM fraction",
    "disorder_fraction_proxy": "Disorder fraction",
    "low_complexity_fraction": "Low complexity",
    "n_glyco_motif_count": "N-glyco motifs",
    "proline_fraction": "Pro fraction",
    "is_secreted": "Secreted",
    "is_membrane": "Membrane",
    "is_cytoplasmic": "Cytoplasmic",
    "is_er_golgi": "ER/Golgi",
    "is_cytoskeleton": "Cytoskeleton",
    "is_projection": "Projection",
    "is_multilocal": "Multi-local",
    "is_in_complex": "In complex",
    "n_complexes": "N complexes",
    "in_large_complex": "Large complex",
    "n_mirna_families": "miRNA families (n)",
    "pest_score_max": "PEST score (max)",
    "pest_score_sum": "PEST score (sum)",
    "n_pest_regions": "PEST regions (n)",
    "pest_fraction": "PEST fraction",
    "kozak_score": "Kozak score",
    "utr3_length": "3′UTR length",
    "cds_length": "CDS length",
    "tm_helix_max_len": "TM helix length",
    "nterm_max_hydrophobic_run_1_30": "N-term hydro run",
}


def make_pivot(imp_df, n_top=N_TOP_FEATURES, exclude_rna=False):
    if exclude_rna:
        imp_df = imp_df[imp_df["feature"] != "rna_rank"].copy()
    pivot = imp_df.pivot_table(
        index="tissue", columns="feature", values="importance", aggfunc="mean"
    )
    top_feats = pivot.mean().nlargest(n_top).index
    sub = pivot[top_feats].copy()
    sub.columns = [FEATURE_LABELS.get(c, c) for c in sub.columns]
    return sub


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
tissue_full_path = ML_DIR / "tissue_feature_importance.csv"
tissue_gene_path = ML_DIR / "tissue_feature_importance_gene_only.csv"

for p in [tissue_full_path, tissue_gene_path]:
    if not p.exists():
        print(f"ERROR: {p} not found.")
        sys.exit(1)

tissue_full_df = pd.read_csv(tissue_full_path)
tissue_gene_df = pd.read_csv(tissue_gene_path)

pivot_full = make_pivot(tissue_full_df, exclude_rna=False)
pivot_gene = make_pivot(tissue_gene_df, exclude_rna=True)

print(f"Full model pivot:      {pivot_full.shape}  (tissues × features)")
print(f"Gene-only pivot:       {pivot_gene.shape}")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(22, 9),
    gridspec_kw={"wspace": 0.55},
)

sns.heatmap(
    pivot_full, cmap="YlOrRd", ax=ax1, linewidths=0.3,
    cbar_kws={"label": "Permutation importance", "shrink": 0.6},
)
ax1.set_title(
    f"Full model top {N_TOP_FEATURES} features\n(RNA rank dominates)",
    fontsize=11, pad=12,
)
ax1.set_xlabel("")
ax1.set_ylabel("")
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=40, ha="right", fontsize=8.5)
ax1.tick_params(axis="y", labelsize=9)

sns.heatmap(
    pivot_gene, cmap="YlOrRd", ax=ax2, linewidths=0.3,
    cbar_kws={"label": "Permutation importance", "shrink": 0.6},
)
ax2.set_title(
    f"Gene-features-only model top {N_TOP_FEATURES} features\n(RNA rank excluded)",
    fontsize=11, pad=12,
)
ax2.set_xlabel("")
ax2.set_ylabel("")
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=40, ha="right", fontsize=8.5)
ax2.tick_params(axis="y", labelsize=9)

plt.suptitle(
    "Tissue-stratified feature importance:\n"
    "intrinsic gene properties as drivers of RNA–protein discordance",
    fontsize=12, y=1.01,
)
plt.tight_layout()

out_path = FIG_DIR / "fig_tissue_heatmap_paired.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {out_path}")
