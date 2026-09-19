"""FASTA parsing utilities for gene/protein feature extraction."""

import math
import re
from collections import Counter

import pandas as pd

# Kyte-Doolittle hydropathy (Kyte & Doolittle 1982)
HYDRO_SCALE = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}

# Average residue masses and water, Expasy FindMod / Compute pI/Mw table (Gasteiger et al. 2005)
AA_WEIGHTS = {
    'A': 71.0788, 'R': 156.1875, 'N': 114.1038, 'D': 115.0886, 'C': 103.1388,
    'E': 129.1155, 'Q': 128.1307, 'G': 57.0519, 'H': 137.1411, 'I': 113.1594,
    'L': 113.1594, 'K': 128.1741, 'M': 131.1926, 'F': 147.1766, 'P': 97.1167,
    'S': 87.0782, 'T': 101.1051, 'W': 186.2132, 'Y': 163.1760, 'V': 99.1326,
}
WATER_AVG = 18.01524

# epestfind hydropathy index: 10 * Kyte-Doolittle + 45 with the tyrosine correction (EMBOSS 6.6.0 epestfind manual)
PEST_HI = {
    'A': 63, 'C': 70, 'D': 10, 'E': 10, 'F': 72, 'G': 41, 'H': 13, 'I': 90, 'K': 6, 'L': 82,
    'M': 64, 'N': 10, 'P': 29, 'Q': 10, 'R': 0, 'S': 36, 'T': 38, 'V': 87, 'W': 36, 'Y': 58,
}
PEST_WINDOW = 10        # epestfind default
PEST_THRESHOLD = 5.0    # epestfind default

FOLDINDEX_WINDOW = 51   # Prilusky et al. 2005

# N-glycosylation sequon N-X-[S/T], X != P
SEQUON = re.compile(r"N(?=[^P][ST])")

_B = "TCAG"
CODON_AA = dict(zip((a + b + c for a in _B for b in _B for c in _B),
                    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"))
_STOP_CODONS = {'TAA', 'TAG', 'TGA'}


def _fraction(seq, aa_set):
    return sum(1 for aa in seq if aa in aa_set) / len(seq) if seq else 0.0


def _low_complexity_fraction(seq, win=20, entropy_thresh=2.2):
    # Custom rule, not SEG: fraction of 20-residue windows with Shannon entropy below 2.2 bits
    if len(seq) < win:
        return 0.0
    n = low = 0
    for i in range(len(seq) - win + 1):
        counts = Counter(seq[i:i + win])
        ent = -sum((c / win) * math.log(c / win, 2) for c in counts.values())
        n += 1
        low += ent < entropy_thresh
    return low / n


def _foldindex_disorder_fraction(seq, win=FOLDINDEX_WINDOW):
    # FoldIndex (Prilusky et al. 2005): 2.785<H> - |<R>| - 1.151, the Uversky et al. 2000 boundary.
    # <H> is Kyte-Doolittle rescaled to 0-1, <R> is (K + R - D - E) / n. Negative = predicted unfolded.
    # Returns the fraction of windows with a negative index; a sequence shorter than the window is one window.
    n = len(seq)
    if n == 0:
        return 0.0
    win = min(win, n)
    h = [0.0]
    q = [0]
    for aa in seq:
        h.append(h[-1] + (HYDRO_SCALE[aa] + 4.5) / 9.0)
        q.append(q[-1] + (aa in "KR") - (aa in "DE"))
    unfolded = 0
    for i in range(n - win + 1):
        mean_h = (h[i + win] - h[i]) / win
        mean_r = abs(q[i + win] - q[i]) / win
        unfolded += (2.785 * mean_h - mean_r - 1.151) < 0
    return unfolded / (n - win + 1)


def _pest_features(seq, win=PEST_WINDOW, threshold=PEST_THRESHOLD):
    # PEST-FIND as in EMBOSS epestfind: regions between R/H/K (sequence ends count as flanks) of at least
    # `win` residues with >=1 P, >=1 D/E and >=1 S/T; score = 0.55 * DEPST - 0.5 * hydrophobicity index.
    # Reproduces the 14 motifs and scores of the manual's EXU2_DROPS example.
    bounds = [-1] + [i for i, aa in enumerate(seq) if aa in "RHK"] + [len(seq)]
    scores = []
    covered = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = seq[a + 1:b]
        if len(r) < win or "P" not in r or not set(r) & set("DE") or not set(r) & set("ST"):
            continue
        masses = [AA_WEIGHTS[aa] for aa in r]
        total = sum(masses)
        depst = 100 * (sum(m for aa, m in zip(r, masses) if aa in "DEPST")
                       - AA_WEIGHTS['E'] - AA_WEIGHTS['P'] - AA_WEIGHTS['T']) / total
        hydro = sum(m * PEST_HI[aa] for aa, m in zip(r, masses)) / total
        score = 0.55 * depst - 0.5 * hydro
        scores.append(score)
        if score >= threshold:
            covered += len(r)
    potential = [s for s in scores if s >= threshold]
    return {
        "pest_score_max": max(scores) if scores else float("nan"),
        "pest_score_sum": sum(potential),
        "n_pest_regions": len(potential),
        "pest_fraction": covered / len(seq) if seq else 0.0,
    }


def codon_weights(cds_list):
    # Sharp & Li 1987 relative adaptiveness: codon count / count of the most used synonymous codon.
    # Met, Trp and stop codons excluded. Reference set = every CDS passed in.
    n = Counter(c[i:i + 3] for c in cds_list for i in range(0, len(c) - 2, 3))
    top = {}
    for cod, aa in CODON_AA.items():
        if aa not in "MW*":
            top[aa] = max(top.get(aa, 0), n[cod])
    return {cod: n[cod] / top[aa] for cod, aa in CODON_AA.items() if aa not in "MW*" and top[aa]}


def _compute_cai(cds_seq, w):
    logs = [math.log(w[cds_seq[i:i + 3]]) for i in range(0, len(cds_seq) - 2, 3)
            if w.get(cds_seq[i:i + 3], 0) > 0]
    return math.exp(sum(logs) / len(logs)) if logs else float("nan")


def _kozak_score(seq, atg_pos):
    # Number of the two key Kozak positions matched: purine at -3 and G at +4 (A of ATG = +1).
    # 2 = strong, 1 = adequate, 0 = weak (Kozak 1986; Hernandez et al. 2019). NaN if -3 is not in the transcript.
    if atg_pos < 3 or atg_pos + 3 >= len(seq):
        return float("nan")
    return int(seq[atg_pos - 3] in "AG") + int(seq[atg_pos + 3] == "G")


def _kozak_category(score):
    if score != score:
        return None
    return {2: "strong", 1: "adequate", 0: "weak"}[int(score)]


def _find_cds(seq):
    # Longest ATG-to-stop open reading frame of at least 30 nt; not the annotated CDS
    best = None
    for m in re.finditer('ATG', seq):
        start = m.start()
        for j in range(start, len(seq) - 2, 3):
            if seq[j:j + 3] in _STOP_CODONS:
                if j - start >= 30 and (best is None or j - start > best[1] - best[0]):
                    best = (start, j)
                break
    return best


def _seq_record(ensembl_id, seq):
    plen = len(seq)
    rec = {
        "ensembl_id": ensembl_id,
        "protein_length": plen,
        "mol_weight_kDa": (sum(AA_WEIGHTS[aa] for aa in seq) + WATER_AVG) / 1000.0,
        "hydrophobicity": sum(HYDRO_SCALE[aa] for aa in seq) / plen,
        "cysteine_fraction": _fraction(seq, set("C")),
        "charged_fraction": _fraction(seq, set("KRDE")),
        "proline_fraction": _fraction(seq, set("P")),
        "n_glyco_motif_count": len(SEQUON.findall(seq)),
        "low_complexity_fraction": _low_complexity_fraction(seq),
        "disorder_fraction_foldindex": _foldindex_disorder_fraction(seq),
    }
    rec.update(_pest_features(seq))
    return rec


def _gc(seq):
    return (seq.count('G') + seq.count('C')) / len(seq) * 100 if seq else None


def _cdna_record(ensembl_id, seq_str):
    slen = len(seq_str)
    if slen == 0:
        return None
    record = {
        'Gene stable ID': ensembl_id,
        'manual_gc_content': _gc(seq_str),
        'manual_cdna_length': slen,
        'cai': None, 'kozak_score': None, 'kozak_category': None,
        'utr5_length': None, 'utr3_length': None, 'cds_length': None,
        'utr5_gc': None, 'utr3_gc': None, 'utr3_to_cds_ratio': None,
    }
    cds = _find_cds(seq_str)
    if cds is None:
        return record
    atg_pos, stop_pos = cds
    utr3_start = stop_pos + 3
    cds_len = stop_pos - atg_pos
    utr3_len = max(0, slen - utr3_start)
    kscore = _kozak_score(seq_str, atg_pos)
    record.update({
        '_cds': seq_str[atg_pos:stop_pos],
        'kozak_score': kscore,
        'kozak_category': _kozak_category(kscore),
        'utr5_length': atg_pos,
        'utr3_length': utr3_len,
        'cds_length': cds_len,
        'utr5_gc': _gc(seq_str[:atg_pos]),
        'utr3_gc': _gc(seq_str[utr3_start:]),
        'utr3_to_cds_ratio': utr3_len / cds_len,
    })
    return record


def _read_fasta(file_path):
    current_id, current_seq = None, []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id:
                    yield current_id, "".join(current_seq).upper()
                current_id = line[1:].split('|')[0].split('.')[0].strip()
                current_seq = []
            else:
                current_seq.append(line)
    if current_id:
        yield current_id, "".join(current_seq).upper()


def parse_cdna_fasta(file_path):
    results = [r for r in (_cdna_record(i, s) for i, s in _read_fasta(file_path)) if r is not None]
    cds_list = [r['_cds'] for r in results if '_cds' in r]
    w = codon_weights(cds_list)
    print(f"  codon weights counted from {len(cds_list):,} open reading frames")
    for r in results:
        if '_cds' in r:
            r['cai'] = _compute_cai(r.pop('_cds'), w)
    return pd.DataFrame(results)


def _one_per_gene(df):
    n_dup = int(df["ensembl_id"].duplicated().sum())
    print(f"  {len(df):,} protein records, {n_dup:,} extra records for a gene already seen (longest kept)")
    return (df.sort_values(["ensembl_id", "protein_length"], ascending=[True, False])
              .drop_duplicates("ensembl_id", keep="first")
              .reset_index(drop=True))


def parse_protein_fasta(file_path):
    """Length, mass and mean hydropathy only."""
    rows = []
    for ensembl_id, seq in _read_fasta(file_path):
        seq = "".join(aa for aa in seq if aa in HYDRO_SCALE)
        if seq:
            rows.append({
                "ensembl_id": ensembl_id,
                "protein_length": len(seq),
                "mol_weight_kDa": (sum(AA_WEIGHTS[aa] for aa in seq) + WATER_AVG) / 1000,
                "hydrophobicity": sum(HYDRO_SCALE[aa] for aa in seq) / len(seq),
            })
    return _one_per_gene(pd.DataFrame(rows))


def parse_protein_fasta_with_features(file_path):
    rows = []
    for ensembl_id, seq in _read_fasta(file_path):
        seq = "".join(aa for aa in seq if aa in HYDRO_SCALE)
        if seq:
            rows.append(_seq_record(ensembl_id, seq))
    return _one_per_gene(pd.DataFrame(rows))
