"""
Variance decomposition. Fully addressed in 05c,d now.
"""


import pandas as pd

from src.config import ML_DIR


scores = pd.read_csv(f"{ML_DIR}/discordance_scores.csv")
prof = pd.read_csv(f"{ML_DIR}/gene_discordance_profiles.csv")

df = scores[['ensembl_id', 'ts_tissue', 'discordance_residual']].dropna().copy()

# keep genes present in most tissues so the design is near-complete
cell = df.groupby(['ensembl_id', 'ts_tissue'])['discordance_residual'].mean().reset_index()
n_tiss = cell['ts_tissue'].nunique()
keep = cell.groupby('ensembl_id')['ts_tissue'].nunique()
keep = keep[keep >= 0.8 * n_tiss].index
cell = cell[cell['ensembl_id'].isin(keep)]
print(f"{cell['ensembl_id'].nunique()} genes x {cell['ts_tissue'].nunique()} tissues after balancing")

grand = cell['discordance_residual'].mean()
gene_mean = cell.groupby('ensembl_id')['discordance_residual'].transform("mean")
tissue_mean = cell.groupby('ts_tissue')['discordance_residual'].transform("mean")


gene_eff = gene_mean - grand
tissue_eff = tissue_mean - grand
inter_eff = cell['discordance_residual'] - gene_mean - tissue_mean + grand

ss_gene = (gene_eff ** 2).sum()
ss_tissue = (tissue_eff ** 2).sum()
ss_inter = (inter_eff ** 2).sum()
ss_total = ((cell['discordance_residual'] - grand) ** 2).sum()

for name, ss in [("gene", ss_gene), ("tissue", ss_tissue),
                 ("gene x tissue", ss_inter)]:
    print(f"{name:14s} {ss/ss_total*100:5.1f}%  of variance")
print(f"{'total checked':14s} {(ss_gene+ss_tissue+ss_inter)/ss_total*100:5.1f}%")


g2c = prof.set_index('ensembl_id')["gene_class"]
cell["gene_class"] = cell['ensembl_id'].map(g2c)

g2c = prof.set_index('ensembl_id')["gene_class"]
cell["gene_class"] = cell['ensembl_id'].map(g2c)

def partition(sub):
    grand = sub['discordance_residual'].mean()
    gm = sub.groupby('ensembl_id')['discordance_residual'].transform("mean")
    tm = sub.groupby('ts_tissue')['discordance_residual'].transform("mean")
    ss_g = ((gm - grand) ** 2).sum()
    ss_t = ((tm - grand) ** 2).sum()
    ss_i = ((sub['discordance_residual'] - gm - tm + grand) ** 2).sum()
    ss_tot = ((sub['discordance_residual'] - grand) ** 2).sum()
    return ss_g/ss_tot*100, ss_t/ss_tot*100, ss_i/ss_tot*100


print(f"{'class':28s}{'gene':>8s}{'tissue':>8s}{'GxT':>8s}{'n_genes':>9s}")
for cls in ["consistently_concordant", "variable", "consistently_suppressed"]:
    sub = cell[cell["gene_class"] == cls]
    if sub['ensembl_id'].nunique() < 5:
        continue
    g, t, i = partition(sub)
    print(f"{cls:28s}{g:7.1f}%{t:7.1f}%{i:7.1f}%{sub['ensembl_id'].nunique():9d}")
