"""
Functions for making gene-level features that can be merged with the master feature matrix.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


# ============================================================================
# 1. Subcellular Location (UniProt as a primary option)
# ============================================================================
# Biological rationale:
#   Secreted proteins leave the producing cell -> IHC shows "not detected"
#     even if the gene is highly transcribed -> systematic discordance.
#   Membrane proteins are partially accessible to IHC but can be missed
#     depending on fixation / permeabilisation protocol.
#   Nuclear proteins are reliably detected by IHC.
#   Multi-compartment proteins have more complex turnover dynamics.
#
# Two sources are possible:
#   - UniProt (default): literature-curated, independent of HPA IHC -> no
#     same platform-same method risk in the detection model.

#   - HPA IF: IF-imaging-based compartment calls from HPA. Shares
#     a resource with HPA IHC labels so the detection model trained with it
#     has a minor leakage concern (it didn't confirm but Uniprot is more complete).
#     This version was retired but the function is still here for the reference and future projects.

# HPA compartment groupings (used by parse_hpa_subcellular)
# _COMPARTMENT_GROUPS = {
#     "is_secreted": {
#         "Vesicles", "Secreted proteins",
#     },
#     "is_membrane": {
#         "Plasma membrane", "Cell Junctions",
#     },
#     "is_nuclear": {
#         "Nucleoplasm", "Nuclear membrane", "Nuclear bodies",
#         "Nuclear speckles", "Nucleoli", "Nucleoli fibrillar center",
#     },
#     "is_cytoplasmic": {
#         "Cytosol",
#     },
#     "is_mitochondrial": {
#         "Mitochondria",
#     },
#     "is_er_golgi": {
#         "Endoplasmic reticulum", "Golgi apparatus",
#     },
#     "is_cytoskeleton": {
#         "Actin filaments", "Intermediate filaments",
#         "Microtubules", "Microtubule ends",
#         "Cytokinetic bridge", "Midbody", "Midbody ring",
#         "Centriolar satellite", "Centrosome",
#     },
# }

# Major compartment flags
_COMPARTMENT_FLAGS = [
    "is_secreted", "is_membrane", "is_nuclear", "is_cytoplasmic",
    "is_mitochondrial", "is_er_golgi", "is_cytoskeleton", "is_projection",
    "n_compartments", "is_multilocal"
]


def parse_uniprot_subcellular(file_path: str | Path, map: str | Path) -> pd.DataFrame:
    """Parse the R-preprocessed UniProt localisation CSV into gene features."""
    df = pd.read_csv(file_path, sep="\t")
    map = pd.read_csv(map, sep="\t")

    col_map_uniprot = {'Gene stable ID': 'ensembl_id',
                       'UniProtKB/Swiss-Prot ID': 'uniprot',
                       'HGNC symbol': 'gene_symbol'}

    map.rename(columns=col_map_uniprot, inplace=True)

    df.rename(columns={"Subcellular location [CC]": "location"}, inplace=True)
    df = df.merge(map, left_on="Entry", right_on="uniprot")
    df.drop_duplicates(subset=['Entry'], inplace=True)
    # Necessary Columns
    df['is_secreted'] = df['location'].str.contains("Secreted|Extracellular", na=False, case=False).astype(int)
    df['is_membrane'] = df['location'].str.contains("Cell membrane|Single-pass|Multi-pass", na=False, case=False).astype(int)
    df['is_nuclear'] = df['location'].str.contains("Nucleus|Nucleoplasm|Nucleolus|Nuclei", na=False, case=False).astype(int)
    df['is_cytoplasmic'] = df['location'].str.contains("Cytoplasm|Cytosol", na=False, case=False).astype(int)
    df['is_mitochondrial'] = df['location'].str.contains("Mitochondri", na=False, case=False).astype(int)
    df['is_er_golgi'] = df['location'].str.contains("Endoplasmic reticulum|Golgi", na=False, case=False).astype(int)
    df['is_cytoskeleton'] = df['location'].str.contains("Cytoskeleton|Microtubule", na=False, case=False).astype(int)
    df['is_projection'] = df['location'].str.contains(
        "Cell projection|Cilium|Axon|growth cone|Ranvier|dendrite|synaptic|synapse|neurite|dendritic spine|postsynaptic|presynaptic|nerve terminal|neuronal projection",
        na=False, case=False).astype(int)
    df['n_compartments'] = df[['is_secreted', 'is_membrane', 'is_nuclear', 'is_cytoplasmic',
                               'is_mitochondrial', 'is_er_golgi', 'is_cytoskeleton', 'is_projection']].sum(axis=1)
    df['is_multilocal'] = (df['n_compartments'] > 1).astype(int)

    out_cols = ["ensembl_id"] + _COMPARTMENT_FLAGS

    return df[out_cols].reset_index(drop=True)


# def parse_hpa_subcellular(file_path: str | Path) -> pd.DataFrame:
#     """Parse HPA subcellular_location.tsv into gene-level features."""
#     df = pd.read_csv(file_path, sep='\t')
#
#     df = df.rename(columns={"Gene": "ensembl_id", "Gene name": "gene_name"})
#
#     records = []
#     for _, row in df.iterrows():
#         ensembl_id = str(row["ensembl_id"]).split('.')[0]
#         all_locs = set()
#         high_confidence_locs = set()  # Enhanced + Supported
#
#         for col in ["Enhanced", "Supported", "Approved", "Uncertain"]:
#             if col in row and pd.notna(row[col]) and str(row[col]).strip():
#                 locs = {s.strip() for s in str(row[col]).split(';') if s.strip()}
#                 all_locs |= locs
#                 if col in ("Enhanced", "Supported"):
#                     high_confidence_locs |= locs
#
#         if not all_locs:
#             continue
#
#         # Build compartment flags (use all confidence levels)
#         flags = {}
#         for group_name, group_locs in _COMPARTMENT_GROUPS.items():
#             flags[group_name] = int(bool(all_locs & group_locs))
#         # HPA has no "projection" supergroup; always 0 for schema parity
#         # with parse_uniprot_subcellular.
#         flags["is_projection"] = 0
#
#         # Count how many major groups this protein belongs to
#         n_major_groups = sum(flags.values())
#
#         rec = {
#             "ensembl_id": ensembl_id,
#             "subcell_reliability": str(row.get("Reliability", "")),
#             "n_compartments": len(all_locs),
#             "main_location": ";".join(sorted(high_confidence_locs)) or ";".join(sorted(all_locs)),
#             **flags,
#             "is_multilocal": int(n_major_groups >= 2),
#         }
#         records.append(rec)
#
#     result = pd.DataFrame(records)
#
#     # Deduplicate (shouldn't happen, but safety)
#     result = result.drop_duplicates("ensembl_id", keep="first").reset_index(drop=True)
#
#     return result


# ============================================================================
# CORUM Protein Complex Membership
# ============================================================================

def parse_corum_complexes(
    file_path: str | Path,
    id_map: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Parse CORUM coreComplexes.txt into gene-level features."""
    df = pd.read_csv(file_path, sep='\t', encoding='utf-8', on_bad_lines='skip')

    # CORUM column names vary across versions; find the subunit column
    subunit_col = None
    for candidate in [
        "subunits(Gene name)",
        "subunits (Gene name)",
        "subunits_gene_name",
        "Subunits (Gene name)",
    ]:
        if candidate in df.columns:
            subunit_col = candidate
            break

    if subunit_col is None:
        for col in df.columns:
            if "subunit" in col.lower() and "gene" in col.lower():
                subunit_col = col
                break

    if subunit_col is None:
        raise ValueError(
            f"Cannot find subunit gene name column in CORUM file. "
            f"Available columns: {list(df.columns)}"
        )

    # Filter to human complexes
    organism_col = None
    for candidate in ["Organism", "organism", "Species"]:
        if candidate in df.columns:
            organism_col = candidate
            break

    if organism_col:
        df = df[df[organism_col].str.contains("Human|Homo sapiens", case=False, na=False)]

    gene_complexes = {}  # gene_symbol -> list of complex sizes

    for _, row in df.iterrows():
        subunits_str = str(row[subunit_col])
        if not subunits_str or subunits_str == 'nan':
            continue

        subunits = [s.strip() for s in subunits_str.split(';') if s.strip()]
        n_subunits = len(set(subunits))

        for gene in set(subunits):
            if gene not in gene_complexes:
                gene_complexes[gene] = []
            gene_complexes[gene].append(n_subunits)

    records = []
    for gene_symbol, sizes in gene_complexes.items():
        records.append({
            "gene_symbol": gene_symbol,
            "is_in_complex": 1,
            "n_complexes": len(sizes),
            "complex_size_mean": float(np.mean(sizes)),
            "complex_size_max": int(max(sizes)),
            "in_large_complex": int(max(sizes) >= 10),
        })

    result = pd.DataFrame(records)

    # Map to Ensembl IDs
    if id_map is not None and "gene_symbol" in id_map.columns and "ensembl_id" in id_map.columns:
        mapping = id_map[["gene_symbol", "ensembl_id"]].drop_duplicates("gene_symbol")
        result = result.merge(mapping, on="gene_symbol", how="left")
        n_mapped = result["ensembl_id"].notna().sum()
        n_total = len(result)
        print(f"CORUM: mapped {n_mapped}/{n_total} genes to Ensembl IDs "
              f"({n_mapped/n_total*100:.1f}%)")
    else:
        result["ensembl_id"] = None

    return result


# ============================================================================
# TargetScan miRNA Target Site Counts
# ============================================================================

def parse_targetscan(
    file_path: str | Path,
    id_map: Optional[pd.DataFrame] = None,
    gene_info_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep='\t', on_bad_lines='skip')

    gene_sym_col = "Gene Symbol"
    transcript_col = "Transcript ID"
    mirna_fam_col = "miRNA family"
    conserved_col = "Total num conserved sites"

    # Filter to human (species ID 9606)
    df = df[df["Species ID"] == 9606].copy()

    if conserved_col is None:
        raise ValueError(
            f"Cannot find conserved site count column. Columns: {list(df.columns)}"
        )
    if gene_sym_col is None:
        raise ValueError(
            f"Cannot find gene symbol column. Columns: {list(df.columns)}"
        )

    # Coerce site counts to numeric
    df[conserved_col] = pd.to_numeric(df[conserved_col], errors='coerce').fillna(0).astype(int)

    # --- Load Gene_info.txt for Ensembl ID mapping ---
    gene_id_map = None
    utr_lengths = None
    if gene_info_path and Path(gene_info_path).exists():
        gi = pd.read_csv(gene_info_path, sep='\t', on_bad_lines='skip')

        gi = gi[gi['Species ID'] == 9606]

        gi['ensembl_id'] = gi['Gene ID'].astype(str).str.split('.').str[0]
        gene_id_map = gi[['Transcript ID', 'ensembl_id']].drop_duplicates('Transcript ID')

        # 3'UTR length proxy (3P-seq tags)
        utr_map = gi[['Gene ID', '3P-seq tags']].copy()
        utr_map['ensembl_id'] = utr_map['Gene ID'].astype(str).str.split('.').str[0]
        utr_map = utr_map.rename(columns={'3P-seq tags': 'utr3_length_ts'})
        utr_lengths = utr_map[['ensembl_id', 'utr3_length_ts']].drop_duplicates('ensembl_id')

    # --- Map transcripts to Ensembl Gene IDs ---
    if gene_id_map is not None and transcript_col:
        df['_transcript_clean'] = df[transcript_col].astype(str).str.split('.').str[0]
        gene_id_map['_transcript_clean'] = gene_id_map[transcript_col].astype(str).str.split('.').str[0]
        gene_id_map = gene_id_map[['_transcript_clean', 'ensembl_id']].drop_duplicates('_transcript_clean')
        df = df.merge(gene_id_map, on='_transcript_clean', how='left')
        df.drop(columns=['_transcript_clean'], inplace=True)
    else:
        df['ensembl_id'] = None

    # --- Aggregate per gene ---
    df['_group_key'] = df['ensembl_id'].fillna(df[gene_sym_col])
    df = df[df['_group_key'].notna()]

    agg = df.groupby('_group_key').agg(
        n_conserved_mirna_sites=(conserved_col, 'sum'),
        n_mirna_families=(mirna_fam_col, 'nunique') if mirna_fam_col else (conserved_col, 'count'),
        ensembl_id=('ensembl_id', 'first'),
        gene_symbol=(gene_sym_col, 'first'),
    ).reset_index(drop=True)

    # --- Density: sites per kb of 3'UTR ---
    # agg = agg.merge(utr_lengths, on='ensembl_id', how='left')
    # agg['mirna_site_density'] = np.where(
    # agg['utr3_length_ts'].notna() & (agg['utr3_length_ts'] > 0),
    # agg['n_conserved_mirna_sites'] / (agg['utr3_length_ts'] / 1000.0),
    # np.nan
    #     )
    # agg.drop(columns=['utr3_length_ts'], inplace=True)

    # --- Fallback mapping for genes without ensembl_id ---
    if id_map is not None and 'gene_symbol' in id_map.columns:
        missing = agg['ensembl_id'].isna()
        if missing.any():
            sym_map = id_map[['gene_symbol', 'ensembl_id']].dropna().drop_duplicates('gene_symbol')
            fill = agg.loc[missing, ['gene_symbol']].merge(sym_map, on='gene_symbol', how='left')
            agg.loc[missing, 'ensembl_id'] = fill['ensembl_id'].values

    n_mapped = agg['ensembl_id'].notna().sum()
    print(f"TargetScan: {len(agg)} genes, {n_mapped} mapped to Ensembl IDs "
          f"({n_mapped/len(agg)*100:.1f}%)")

    return agg


# ============================================================================
# ID Mapping Loader
# ============================================================================

def load_id_map(
    biomart_path: Optional[str | Path] = None
) -> pd.DataFrame:
    if biomart_path and Path(biomart_path).exists():
        bm = pd.read_csv(biomart_path, sep='\t')
        col_map = {'Gene stable ID': 'ensembl_id',
                   'NCBI gene (formerly Entrezgene) ID': 'entrez_id',
                   'HGNC symbol': 'gene_symbol'}
        bm = bm.rename(columns=col_map)

        needed = {'ensembl_id'}
        if not needed.issubset(bm.columns):
            raise ValueError(f"BioMart file missing columns. Found: {list(bm.columns)}")

        # Probably fine without this but just in case
        bm['ensembl_id'] = bm['ensembl_id'].astype(str).str.split('.').str[0]
        bm['entrez_id'] = bm['entrez_id'].astype(str).replace('NaN', pd.NA)
        return bm

    raise FileNotFoundError(
        "No ID mapping source available. Provide either biomart_path or master_matrix_path."
    )


# ============================================================================
# Master merge function
# ============================================================================

def build_external_features(
    external_dir: str | Path,
    output_path: Optional[str | Path] = None,
    loc_source: str = "uniprot",
) -> pd.DataFrame:
    ext_dir = Path(external_dir)

    # Load ID mapping
    biomart_path = ext_dir / "ensembl_entrez_symbol_map.tsv"
    try:
        id_map = load_id_map(
            biomart_path=biomart_path if biomart_path.exists() else None,
        )
        print(f"ID map loaded: {len(id_map)} entries")
    except FileNotFoundError:
        print("WARNING: No ID mapping available. Some features will lack Ensembl IDs.")

    frames = []

    uniprot_loc_path = ext_dir / "uniprotkb_AND_model_organism_9606_2026_05_26.tsv"
    uniprot_to_ensembl_id_map_path = ext_dir / "ensembl_uniprot_map.tsv"

    if uniprot_loc_path.exists() and uniprot_to_ensembl_id_map_path.exists():
        df_loc = parse_uniprot_subcellular(uniprot_loc_path, uniprot_to_ensembl_id_map_path)
    else:
        raise FileNotFoundError("Uniprot file does not exist.")

    for col in _COMPARTMENT_FLAGS:
        if col in df_loc.columns:
            n = int(df_loc[col].sum())
            print(f"    {col:25s}  {n:6d}  ({n/len(df_loc)*100:.1f}%)")
            n_ml = int(df_loc["is_multilocal"].sum())
            print(f"{'is_multilocal':25s}  {n_ml:6d}  "
                  f"({n_ml/len(df_loc)*100:.1f}%)")

    feature_cols = (
        ["ensembl_id"]
        + _COMPARTMENT_FLAGS
    )
    frames.append(df_loc[[c for c in feature_cols if c in df_loc.columns]])

    corum_path = ext_dir / "corum_human_complexes.txt"
    if corum_path.exists():
        print("\nParsing CORUM complexes...")

        sym_map = None
        if id_map is not None and "gene_symbol" in id_map.columns:
            sym_map = id_map[["gene_symbol", "ensembl_id"]].dropna().drop_duplicates("gene_symbol")
        df_corum = parse_corum_complexes(corum_path, id_map=sym_map)
        print(f"  {len(df_corum)} genes in CORUM complexes")

        feature_cols = [
            "ensembl_id", "is_in_complex", "n_complexes",
            "complex_size_mean", "complex_size_max", "in_large_complex",
        ]
        existing = [c for c in feature_cols if c in df_corum.columns]
        df_corum_clean = df_corum[existing].dropna(subset=["ensembl_id"])
        if len(df_corum_clean) > 0:
            df_corum_clean = df_corum_clean.drop_duplicates("ensembl_id")
            frames.append(df_corum_clean)
    else:
        raise FileNotFoundError("Corum file does not exist.")

    # --- TargetScan ---
    ts_path = ext_dir / "Summary_Counts.default_predictions.txt"
    if ts_path.exists():
        print("\nParsing TargetScan miRNA targets...")
        # Gene_info.txt has Ensembl IDs directly
        gi_path = ext_dir / "Gene_info.txt"
        sym_map = None
        if id_map is not None and "gene_symbol" in id_map.columns:
            sym_map = id_map[["gene_symbol", "ensembl_id"]].dropna().drop_duplicates("gene_symbol")
        df_ts = parse_targetscan(
            ts_path,
            id_map=sym_map,
            gene_info_path=gi_path if gi_path.exists() else None,
        )
        print(f"  {len(df_ts)} genes with miRNA data")

        feature_cols = [
            "ensembl_id", "n_conserved_mirna_sites", "n_mirna_families",
            "mirna_site_density",
        ]
        existing = [c for c in feature_cols if c in df_ts.columns]
        df_ts_clean = df_ts[existing].dropna(subset=["ensembl_id"])
        if len(df_ts_clean) > 0:
            df_ts_clean = df_ts_clean.drop_duplicates("ensembl_id")
            frames.append(df_ts_clean)
    else:
        raise FileNotFoundError("TargetScan file does not exist.")

    # --- Merge all ---
    if not frames:
        print("\nNo external features parsed.")
        return pd.DataFrame(columns=["ensembl_id"])

    result = frames[0]
    for df in frames[1:]:
        result = result.merge(df, on="ensembl_id", how="outer")

    binary_fill = {
        "is_in_complex": 0,
        "in_large_complex": 0,
        "is_secreted": 0, "is_membrane": 0, "is_nuclear": 0,
        "is_cytoplasmic": 0, "is_mitochondrial": 0,
        "is_er_golgi": 0, "is_cytoskeleton": 0, "is_projection": 0,
        "is_multilocal": 0,
        "n_compartments": 0
    }
    for col, val in binary_fill.items():
        if col in result.columns:
            result[col] = result[col].fillna(val).astype(int)

    # Fill count/continuous features with 0 where appropriate
    count_fill = {
        "n_complexes": 0,
        "complex_size_mean": 0.0,
        "complex_size_max": 0,
        "n_conserved_mirna_sites": 0,
        "n_mirna_families": 0,
    }
    int_cols = {"n_complexes", "complex_size_max",
                "n_conserved_mirna_sites", "n_mirna_families"}

    for col, val in count_fill.items():
        if col in result.columns:
            result[col] = result[col].fillna(val)
            if col in int_cols:
                result[col] = result[col].astype(int)

    print(f"\nFinal external feature table: {len(result)} genes x {len(result.columns)} columns")

    if output_path:
        result.to_csv(output_path, index=False)
        print(f"Saved to {output_path}")

    return result