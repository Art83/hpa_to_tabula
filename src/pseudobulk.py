"""RNA pseudobulk aggregation."""

import pandas as pd


def get_ensg_ids(adata) -> pd.Index:
    if "ensembl_id" in adata.var.columns:
        ids = adata.var["ensembl_id"].astype(str).str.split(".").str[0]
    else:
        ids = pd.Index(adata.var_names).astype(str).str.split(".").str[0]
    return ids


TS_TISSUE_TO_FILE = {
    "Liver": "liver",
    "Lung": "lung",
    "Kidney": "kidney",
    "Pancreas": "pancreas",
    "Skin": "skin",
    "Stomach": "stomach",
    "Prostate": "prostate",
    "Ovary": "ovary",
    "Spleen": "spleen",
    "Eye": "eye",
    "Heart": "heart",
    "Muscle": "muscle",
    "Testis": "testis",
    "Bladder": "bladder",
    "Uterus": "uterus",
    "Trachea": "trachea",
    "Tongue": "tongue",
    "Mammary": "mammary",
    "Large Intestine": "l.intestine",
    "Small Intestine": "s.intestine",
    "Lymph Node": "lymph_node",
    "Bone Marrow": "bone_marrow",
    "Salivary Gland": "salivary_gland",
}


def aggregate_group(g):
    """Aggregate a group of duplicate rows into one."""
    # Take the row with the highest protein_score
    rel_order = {"Enhanced": 0, "Supported": 1, "Approved": 2}
    best_idx = g["protein_score"].idxmax()
    result = g.loc[best_idx].copy()

    # Override reliability with the best available in the group
    rels = g["Reliability"].dropna().unique()
    if len(rels) > 0:
        best_rel = min(rels, key=lambda r: rel_order.get(r, 99))
        result["Reliability"] = best_rel

    result["n_hpa_celltypes_aggregated"] = g["Cell type"].nunique()

    return result