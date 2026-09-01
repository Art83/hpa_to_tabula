"""Feature block definitions for ML experiments."""

FEATURE_LABELS = {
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
    "utr3_length": "3′UTR length",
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
    "cds_length": "CDS length",
    "nterm_max_hydrophobic_run_1_30": "N-term hydro run",
    "uorf_count": "uORF count",
    "uorf_max_length_aa": "Max uORF length (aa)",
    "uorf_mean_length_aa": "Mean uORF length (aa)",
    "uorf_mean_phastcon": "Mean uORF PhastCons",
    "has_uorf": "Presence of uORF",
    "rbp_n_binding_rbps": "Number of binding RBPs",
    "rbp_hur_binding": "Binding by HuR (ELAVL1)",
    "rbp_hnrnp_binding": "Binding by hnRNP family",
    "rbp_pumilio_binding": "Binding by Pumilio (PUM1/2)",
    "rbp_destab_binding": "Binding by mRNA destabilizing RBPs"
}

# ============================================================================
# PROTEIN-LEVEL FEATURES (computed from amino acid sequence)
# ============================================================================

# Basic protein biophysics (3 features)
PROTEIN_BIOPHYSICS = [
    "protein_length",
    "mol_weight_kDa",
    "hydrophobicity",
]

# Extended protein biophysics (basic + 11 more = 14 features, includes TM/disorder proxies)
PROTEIN_BIOPHYSICS_EXTENDED = PROTEIN_BIOPHYSICS + [
    "nterm_hydro_mean_1_25",
    "nterm_max_hydrophobic_run_1_30",
    "tm_helix_count_proxy",
    "tm_helix_max_len",
    "tm_fraction",
    "cysteine_fraction",
    "charged_fraction",
    "proline_fraction",
    "n_glyco_motif_count",
    "low_complexity_fraction",
    "disorder_fraction_proxy",
]

# PEST degradation motifs (4 features)
# Proxy for protein half-life: strong PEST motifs -> rapid proteasomal
# degradation -> high RNA but low steady-state protein (discordance).
PROTEIN_DEGRADATION = [
    "pest_score_max",
    "pest_score_sum",
    "n_pest_regions",
    "pest_fraction",
]

# All protein-level features (3+11+4=18 features)
PROTEIN_ALL = PROTEIN_BIOPHYSICS_EXTENDED + PROTEIN_DEGRADATION

# ============================================================================
# TRANSCRIPT-LEVEL FEATURES (computed from cDNA sequence / BioMart)
# ============================================================================

# Transcript structure features (4 features)
TRANSCRIPT_STRUCTURE = [
    "manual_gc_content",
    "Transcript count",
    "exon_count",
    "Transcript length (including UTRs and CDS)",
]

# Translational efficiency features (8 features)
# CAI: high -> codons match abundant tRNAs -> faster translation -> more protein.
# Kozak: strong context -> efficient ribosome initiation -> more protein.
# UTR lengths: long 5'UTR -> suppressed translation, long 3'UTR -> more
#   miRNA target sites and regulatory elements.
TRANSLATION_EFFICIENCY = [
    "cai",
    "kozak_score",
    "utr5_length",
    "utr3_length",
    "cds_length",
    "utr5_gc",
    "utr3_gc",
    "utr3_to_cds_ratio",
]

# All transcript-level features (4+8=12 features)
TRANSCRIPT_ALL = TRANSCRIPT_STRUCTURE + TRANSLATION_EFFICIENCY

# all features derived from sequence (12+18=30 features)
ALL_GENE_FEATURES = PROTEIN_ALL + TRANSCRIPT_ALL
# ============================================================================
# (Features derived from HPA subcellular, Uniprot, CORUM, TargetScan)
# ============================================================================

# HPA / UniProt subcellular localisation (10 features)
# Binary flags for major compartment groups. Default source is UniProt.
SUBCELLULAR_LOCATION = [
    "n_compartments",
    "is_secreted",
    "is_membrane",
    "is_nuclear",
    "is_cytoplasmic",
    "is_mitochondrial",
    "is_er_golgi",
    "is_cytoskeleton",
    "is_projection",
    "is_multilocal",
]

# CORUM protein complex membership (5 features)
# Proteins in obligate complexes are degraded when partners are absent
# (orphan subunit degradation) -> cell-type–specific discordance.
COMPLEX_MEMBERSHIP = [
    "is_in_complex",
    "n_complexes",
    "complex_size_mean",
    "complex_size_max",
    "in_large_complex",
]

# TargetScan miRNA target predictions (3 features)
# Conserved miRNA target sites in 3 'UTR -> mRNA degradation + translational
# repression -> RNA detected but protein reduced.
MIRNA_REGULATION = [
    "n_conserved_mirna_sites",
    "n_mirna_families",
    "mirna_site_density",
]
# ============================================================================
# uORF FEATURES (from sORFs.org via parse_sorfs_sql.py, 5 features)
# uORFs in 5'UTR compete with main ORF for ribosomes -> translational repression
# -> high RNA but reduced protein output.
# ============================================================================
UORF_FEATURES = [
    "uorf_count",
    "uorf_max_length_aa",
    "uorf_mean_length_aa",
    "uorf_mean_phastcon",
    "has_uorf",
]

# ============================================================================
# RBP BINDING FEATURES (from ENCODE eCLIP, 5 features)
# RNA-binding protein occupancy -> post-transcriptional regulation of
# mRNA stability and translation -> primary determinant of discordance
# beyond miRNA targeting.
# ============================================================================
RBP_FEATURES = [
    "rbp_n_binding_rbps",
    "rbp_hur_binding",
    "rbp_hnrnp_binding",
    "rbp_pumilio_binding",
    "rbp_binding_density",
]


# I tried this, but it didn't change ML metrics even a little bit (surprisingly). This didn't go into paper. Just a note to get back to it.
# GNOMAD_FEATURES = [
#     'lof.pLI',
#     'lof.oe_ci.upper',
#     'lof.oe',
#     'lof.z_score',
#     'mis.z_score',
#     'mis.oe',
#     'syn.z_score',
#     'syn.oe',
# ]


# EXTERNAL_ALL = SUBCELLULAR_LOCATION + COMPLEX_MEMBERSHIP + MIRNA_REGULATION + GNOMAD_FEATURES
EXTERNAL_ALL = SUBCELLULAR_LOCATION + COMPLEX_MEMBERSHIP + MIRNA_REGULATION


# ============================================================================
# COMPLETE FEATURE SET (sequence + external, 18+30=48 features; all: 48+5+5=58)
# ============================================================================
ALL_FEATURES_V3 = ALL_GENE_FEATURES + EXTERNAL_ALL
ALL_FEATURES_V4 = ALL_GENE_FEATURES + EXTERNAL_ALL + UORF_FEATURES + RBP_FEATURES
