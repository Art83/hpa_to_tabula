"""FASTA parsing utilities for gene/protein feature extraction."""

import math
import re
import pandas as pd

HYDRO_SCALE = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}

AA_WEIGHTS = {
    'A': 71.08, 'R': 156.18, 'N': 114.10, 'D': 115.09, 'C': 103.14,
    'E': 129.12, 'Q': 128.13, 'G': 57.05, 'H': 137.14, 'I': 113.16,
    'L': 113.16, 'K': 128.17, 'M': 131.19, 'F': 147.18, 'P': 97.12,
    'S': 87.08, 'T': 101.11, 'W': 186.21, 'Y': 163.18, 'V': 99.13,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hydro_array(seq: str):
    return [HYDRO_SCALE.get(aa, 0.0) for aa in seq]


def _mean(xs):
    return sum(xs) / max(len(xs), 1)


def _fraction(seq: str, aa_set: set):
    if not seq:
        return 0.0
    return sum(1 for aa in seq if aa in aa_set) / len(seq)


def _count_n_glyco_motifs(seq: str):
    """N-X-[S/T] where X != P."""
    cnt = 0
    for i in range(len(seq) - 2):
        a, b, c = seq[i], seq[i + 1], seq[i + 2]
        if a == "N" and b != "P" and c in ("S", "T"):
            cnt += 1
    return cnt


def _max_hydrophobic_run(h, threshold=1.6, allow_gaps=0):
    """Longest run where h[i] > threshold. Proxy for signal peptides / TM helices."""
    best = 0
    run = 0
    gaps = 0
    for x in h:
        if x > threshold:
            run += 1
            gaps = 0
        else:
            if allow_gaps > 0 and run > 0 and gaps < allow_gaps:
                gaps += 1
                run += 1
            else:
                best = max(best, run)
                run = 0
                gaps = 0
    best = max(best, run)
    return best


def _find_hydrophobic_segments(h, threshold=1.6, min_len=18, allow_gaps=1):
    """Returns list of (start, end) segments qualifying as hydrophobic (TM-helix proxy)."""
    segs = []
    start = None
    gaps = 0
    for i, x in enumerate(h):
        if x > threshold:
            if start is None:
                start = i
            gaps = 0
        else:
            if start is not None and gaps < allow_gaps:
                gaps += 1
            else:
                if start is not None:
                    end = i
                    if (end - start) >= min_len:
                        segs.append((start, end))
                start = None
                gaps = 0
    if start is not None:
        end = len(h)
        if (end - start) >= min_len:
            segs.append((start, end))
    return segs


def _low_complexity_fraction(seq: str, win=20, entropy_thresh=2.2):
    """Fraction of windows whose Shannon entropy is low (low complexity proxy)."""
    if len(seq) < win:
        return 0.0
    n = 0
    low = 0
    for i in range(0, len(seq) - win + 1):
        w = seq[i:i + win]
        counts = {}
        for aa in w:
            counts[aa] = counts.get(aa, 0) + 1
        ent = 0.0
        for c in counts.values():
            p = c / win
            ent -= p * math.log(p + 1e-12, 2)
        n += 1
        if ent < entropy_thresh:
            low += 1
    return low / max(n, 1)


def _uversky_disorder_fraction(seq: str, win=25):
    """Crude disorder proxy inspired by Uversky heuristic."""
    if len(seq) < win:
        return 0.0
    h = _hydro_array(seq)
    charged = set("KRDE")
    n = 0
    dis = 0
    for i in range(0, len(seq) - win + 1):
        w = seq[i:i + win]
        wh = h[i:i + win]
        charge_frac = _fraction(w, charged)
        hydro_mean = _mean(wh)
        if (charge_frac >= 0.32) and (hydro_mean <= 0.2):
            dis += 1
        n += 1
    return dis / max(n, 1)


# ---------------------------------------------------------------------------
# PEST motif scoring (protein degradation proxy)
# ---------------------------------------------------------------------------
_PEST_POSITIVE = set("RKH")
_PEST_RESIDUES = set("PESTD")


def _pest_score_region(region: str) -> float:
    """Score a single inter-positive-charge region for PEST character.

    The score is: 0.22 * (PEST fraction) - 0.005 * length.
    Regions shorter than 12 residues are ignored (too short to be
    recognised by the ubiquitin-proteasome system).
    Returns a negative value for non-PEST regions, positive for PEST.
    """
    rlen = len(region)
    if rlen < 12:
        return -1.0

    pest_count = sum(1 for aa in region if aa in _PEST_RESIDUES)
    pest_frac = pest_count / rlen

    # Weighted score following the ePESTfind approach
    # Enrichment in PEST residues is rewarded; length is mildly penalised
    score = 0.22 * pest_frac - 0.005 * rlen
    return score


def _find_pest_regions(seq: str, threshold: float = 0.0):
    # Find positions of all positively charged residues
    pos_positions = [-1]  # virtual boundary at start
    for i, aa in enumerate(seq):
        if aa in _PEST_POSITIVE:
            pos_positions.append(i)
    pos_positions.append(len(seq))  # virtual boundary at end

    regions = []
    for j in range(len(pos_positions) - 1):
        start = pos_positions[j] + 1
        end = pos_positions[j + 1]
        if end - start < 12:
            continue
        region = seq[start:end]
        score = _pest_score_region(region)
        if score >= threshold:
            regions.append({
                "start": start,
                "end": end,
                "length": end - start,
                "score": score,
                "sequence": region,
            })
    return regions


def _pest_features(seq: str):
    regions = _find_pest_regions(seq, threshold=0.0)
    if not regions:
        return {
            "pest_score_max": 0.0,
            "pest_score_sum": 0.0,
            "n_pest_regions": 0,
            "pest_fraction": 0.0,
        }
    scores = [r["score"] for r in regions]
    covered = sum(r["length"] for r in regions)
    return {
        "pest_score_max": max(scores),
        "pest_score_sum": sum(scores),
        "n_pest_regions": len(regions),
        "pest_fraction": covered / len(seq) if len(seq) > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Codon Adaptation Index (CAI), translational efficiency proxy
# ---------------------------------------------------------------------------
_HUMAN_CODON_W = {
    # Phe
    'TTT': 0.452, 'TTC': 1.000,
    # Leu
    'TTA': 0.128, 'TTG': 0.206, 'CTT': 0.206, 'CTC': 0.317,
    'CTA': 0.115, 'CTG': 1.000,
    # Ile
    'ATT': 0.490, 'ATC': 1.000, 'ATA': 0.243,
    # Met (single codon)
    'ATG': 1.000,
    # Val
    'GTT': 0.261, 'GTC': 0.419, 'GTA': 0.165, 'GTG': 1.000,
    # Ser
    'TCT': 0.621, 'TCC': 0.724, 'TCA': 0.483, 'TCG': 0.172,
    'AGT': 0.483, 'AGC': 1.000,
    # Pro
    'CCT': 0.586, 'CCC': 1.000, 'CCA': 0.552, 'CCG': 0.207,
    # Thr
    'ACT': 0.480, 'ACC': 1.000, 'ACA': 0.560, 'ACG': 0.240,
    # Ala
    'GCT': 0.519, 'GCC': 1.000, 'GCA': 0.444, 'GCG': 0.185,
    # Tyr
    'TAT': 0.434, 'TAC': 1.000,
    # Stop codons (excluded from CAI)
    'TAA': 0.0, 'TAG': 0.0, 'TGA': 0.0,
    # His
    'CAT': 0.424, 'CAC': 1.000,
    # Gln
    'CAA': 0.346, 'CAG': 1.000,
    # Asn
    'AAT': 0.465, 'AAC': 1.000,
    # Lys
    'AAA': 0.432, 'AAG': 1.000,
    # Asp
    'GAT': 0.464, 'GAC': 1.000,
    # Glu
    'GAA': 0.427, 'GAG': 1.000,
    # Cys
    'TGT': 0.449, 'TGC': 1.000,
    # Trp (single codon)
    'TGG': 1.000,
    # Arg
    'CGT': 0.159, 'CGC': 0.376, 'CGA': 0.200, 'CGG': 0.376,
    'AGA': 0.753, 'AGG': 1.000,
    # Gly
    'GGT': 0.282, 'GGC': 0.595, 'GGA': 0.416, 'GGG': 1.000,
}

_STOP_CODONS = {'TAA', 'TAG', 'TGA'}


def _compute_cai(cds_seq: str) -> float:
    log_sum = 0.0
    n = 0
    for i in range(0, len(cds_seq) - 2, 3):
        codon = cds_seq[i:i + 3]
        if len(codon) < 3:
            break
        if codon in _STOP_CODONS:
            break
        w = _HUMAN_CODON_W.get(codon)
        if w is not None and w > 0:
            log_sum += math.log(w)
            n += 1
    if n == 0:
        return 0.0
    return math.exp(log_sum / n)


# ---------------------------------------------------------------------------
# Kozak context scoring (translation initiation efficiency)
# ---------------------------------------------------------------------------

def _kozak_score(seq: str, atg_pos: int) -> float:

    score = 0.0
    total_weight = 0.0

    # Position -3 (most important): A or G
    pos = atg_pos - 3
    weight = 3.0  # heavily weighted
    total_weight += weight
    if 0 <= pos < len(seq):
        if seq[pos] in ('A', 'G'):
            score += weight
        # partial credit for pyrimidine
    else:
        pass  # can't score, leave at 0

    # Position +4 (second most important): G
    # +1 = A of ATG, so +4 = atg_pos + 3
    pos = atg_pos + 3
    weight = 2.0
    total_weight += weight
    if 0 <= pos < len(seq):
        if seq[pos] == 'G':
            score += weight

    # Position -1: C (minor)
    pos = atg_pos - 1
    weight = 1.0
    total_weight += weight
    if 0 <= pos < len(seq):
        if seq[pos] == 'C':
            score += weight

    # Position -2: C (minor)
    pos = atg_pos - 2
    weight = 1.0
    total_weight += weight
    if 0 <= pos < len(seq):
        if seq[pos] == 'C':
            score += weight

    # Position -4: any purine is mildly favourable
    pos = atg_pos - 4
    weight = 0.5
    total_weight += weight
    if 0 <= pos < len(seq):
        if seq[pos] in ('A', 'G'):
            score += weight

    # Position -5: any purine is mildly favourable
    pos = atg_pos - 5
    weight = 0.5
    total_weight += weight
    if 0 <= pos < len(seq):
        if seq[pos] in ('A', 'G'):
            score += weight

    if total_weight == 0:
        return 0.0
    return score / total_weight


def _kozak_category(score: float) -> str:
    if score >= 0.75:
        return "strong"
    elif score >= 0.45:
        return "moderate"
    else:
        return "weak"


# ---------------------------------------------------------------------------
# CDS / UTR extraction from full-length transcript
# ---------------------------------------------------------------------------

def _find_cds(seq: str):
    best = None
    for m in re.finditer('ATG', seq):
        start = m.start()
        # scan in-frame for stop codon
        for j in range(start, len(seq) - 2, 3):
            codon = seq[j:j + 3]
            if codon in _STOP_CODONS:
                orf_len = j - start
                if orf_len >= 30:  # minimum ~10 amino acids
                    if best is None or orf_len > (best[1] - best[0]):
                        best = (start, j)
                break
    return best


def _seq_record(ensembl_id: str, seq: str):
    plen = len(seq)
    weight = sum(AA_WEIGHTS.get(aa, 0.0) for aa in seq) + 18.02
    hydro_all = sum(HYDRO_SCALE.get(aa, 0.0) for aa in seq) / plen

    h = _hydro_array(seq)

    # N-terminus features (signal peptide proxy)
    n = min(25, plen)
    h_nterm = h[:n]
    nterm_hydro_mean_1_25 = _mean(h_nterm)
    nterm_max_hydrophobic_run_1_30 = _max_hydrophobic_run(
        h[:min(30, plen)], threshold=1.6, allow_gaps=0
    )

    # Hydrophobic segments (TM proxy)
    segs = _find_hydrophobic_segments(h, threshold=1.6, min_len=18, allow_gaps=1)
    tm_helix_count_proxy = len(segs)
    tm_helix_max_len = max((e - s) for s, e in segs) if segs else 0
    tm_fraction = (sum((e - s) for s, e in segs) / plen) if segs else 0.0

    # Composition / motifs
    cysteine_fraction = _fraction(seq, set("C"))
    charged_fraction = _fraction(seq, set("KRDE"))
    proline_fraction = _fraction(seq, set("P"))
    n_glyco_motif_count = _count_n_glyco_motifs(seq)

    # Low complexity / disorder proxies
    lc_fraction = _low_complexity_fraction(seq, win=20, entropy_thresh=2.2)
    disorder_frac = _uversky_disorder_fraction(seq, win=25)

    # PEST motifs (protein degradation / half-life proxy)
    pest = _pest_features(seq)

    return {
        "ensembl_id": ensembl_id,
        "protein_length": plen,
        "mol_weight_kDa": weight / 1000.0,
        "hydrophobicity": hydro_all,
        "nterm_hydro_mean_1_25": float(nterm_hydro_mean_1_25),
        "nterm_max_hydrophobic_run_1_30": int(nterm_max_hydrophobic_run_1_30),
        "tm_helix_count_proxy": int(tm_helix_count_proxy),
        "tm_helix_max_len": int(tm_helix_max_len),
        "tm_fraction": float(tm_fraction),
        "cysteine_fraction": float(cysteine_fraction),
        "charged_fraction": float(charged_fraction),
        "proline_fraction": float(proline_fraction),
        "n_glyco_motif_count": int(n_glyco_motif_count),
        "low_complexity_fraction": float(lc_fraction),
        "disorder_fraction_proxy": float(disorder_frac),
        "pest_score_max": float(pest["pest_score_max"]),
        "pest_score_sum": float(pest["pest_score_sum"]),
        "n_pest_regions": int(pest["n_pest_regions"]),
        "pest_fraction": float(pest["pest_fraction"]),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _cdna_record(ensembl_id: str, seq_str: str):
    slen = len(seq_str)
    if slen == 0:
        return None

    gc = (seq_str.count('G') + seq_str.count('C')) / slen * 100
    codons = [seq_str[i:i + 3] for i in range(0, slen - 2, 3)]
    complexity = len(set(codons)) / 64 if codons else 0

    record = {
        'Gene stable ID': ensembl_id,
        'manual_gc_content': gc,
        'manual_cdna_length': slen,
        'sequence_complexity': complexity,
        'cai': None,
        'kozak_score': None,
        'kozak_category': None,
        'utr5_length': None,
        'utr3_length': None,
        'cds_length': None,
        'utr5_gc': None,
        'utr3_gc': None,
        'utr3_to_cds_ratio': None,
    }

    # Try to find the longest ORF
    cds = _find_cds(seq_str)
    if cds is not None:
        atg_pos, stop_pos = cds
        cds_seq = seq_str[atg_pos:stop_pos]
        cds_len = stop_pos - atg_pos

        # CAI
        record['cai'] = _compute_cai(cds_seq)

        # Kozak context
        kscore = _kozak_score(seq_str, atg_pos)
        record['kozak_score'] = kscore
        record['kozak_category'] = _kozak_category(kscore)

        # UTR lengths
        utr5_len = atg_pos  # bases before ATG
        # 3'UTR starts after stop codon (stop codon is 3 bases)
        utr3_start = stop_pos + 3
        utr3_len = max(0, slen - utr3_start)

        record['utr5_length'] = utr5_len
        record['utr3_length'] = utr3_len
        record['cds_length'] = cds_len

        # UTR GC content (can differ from overall GC and affects stability)
        if utr5_len > 0:
            utr5_seq = seq_str[:atg_pos]
            record['utr5_gc'] = (
                (utr5_seq.count('G') + utr5_seq.count('C')) / utr5_len * 100
            )
        if utr3_len > 0:
            utr3_seq = seq_str[utr3_start:]
            record['utr3_gc'] = (
                (utr3_seq.count('G') + utr3_seq.count('C')) / utr3_len * 100
            )

        # 3'UTR-to-CDS ratio (long 3'UTRs harbour more regulatory elements)
        if cds_len > 0:
            record['utr3_to_cds_ratio'] = utr3_len / cds_len

    return record


def parse_cdna_fasta(file_path):
    results = []
    with open(file_path, 'r') as f:
        current_id = None
        current_seq = []

        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id:
                    seq_str = "".join(current_seq).upper()
                    rec = _cdna_record(current_id, seq_str)
                    if rec is not None:
                        results.append(rec)

                current_id = line[1:].split('|')[0].split('.')[0].strip()
                current_seq = []
            else:
                current_seq.append(line)

        # Process the very last entry
        if current_id:
            seq_str = "".join(current_seq).upper()
            rec = _cdna_record(current_id, seq_str)
            if rec is not None:
                results.append(rec)

    return pd.DataFrame(results)


def parse_protein_fasta(file_path):
    """Parse protein FASTA file and return DataFrame with basic protein features."""
    results = []
    with open(file_path, 'r') as f:
        current_id, current_seq = None, []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id:
                    seq = "".join(current_seq).upper().replace('*', '')
                    if len(seq) > 0:
                        plen = len(seq)
                        weight = sum(AA_WEIGHTS.get(aa, 0) for aa in seq) + 18.02
                        hydro = sum(HYDRO_SCALE.get(aa, 0) for aa in seq) / plen
                        results.append({
                            "ensembl_id": current_id,
                            "protein_length": plen,
                            "mol_weight_kDa": weight / 1000,
                            "hydrophobicity": hydro,
                        })
                current_id = line[1:].split('|')[0].split('.')[0].strip()
                current_seq = []
            else:
                current_seq.append(line)

        # flush last record
        if current_id:
            seq = "".join(current_seq).upper().replace('*', '')
            if len(seq) > 0:
                plen = len(seq)
                weight = sum(AA_WEIGHTS.get(aa, 0) for aa in seq) + 18.02
                hydro = sum(HYDRO_SCALE.get(aa, 0) for aa in seq) / plen
                results.append({
                    "ensembl_id": current_id,
                    "protein_length": plen,
                    "mol_weight_kDa": weight / 1000,
                    "hydrophobicity": hydro,
                })

    df = pd.DataFrame(results)

    # keep the longest protein if duplicates exist
    df = (df.sort_values(["ensembl_id", "protein_length"], ascending=[True, False])
            .drop_duplicates("ensembl_id", keep="first")
            .reset_index(drop=True))

    df["isoform_rule"] = "MANE_Select"
    return df


def parse_protein_fasta_with_features(file_path):
    results = []
    with open(file_path, 'r') as f:
        current_id, current_seq = None, []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id:
                    seq = "".join(current_seq).upper().replace('*', '')
                    seq = "".join([aa for aa in seq if aa in HYDRO_SCALE])
                    if len(seq) > 0:
                        results.append(_seq_record(current_id, seq))
                current_id = line[1:].split('|')[0].split('.')[0].strip()
                current_seq = []
            else:
                current_seq.append(line)

        # flush last
        if current_id:
            seq = "".join(current_seq).upper().replace('*', '')
            seq = "".join([aa for aa in seq if aa in HYDRO_SCALE])
            if len(seq) > 0:
                results.append(_seq_record(current_id, seq))

    df = pd.DataFrame(results)

    # keep longest isoform if duplicates exist
    df = (df.sort_values(["ensembl_id", "protein_length"], ascending=[True, False])
            .drop_duplicates("ensembl_id", keep="first")
            .reset_index(drop=True))

    df["isoform_rule"] = "MANE_Select"
    return df