"""
Downloading external reference data for features.

Fetching:
  1. HPA subcellular location data (superseded by Uniprot data)
  2. CORUM protein complex membership (Won't work, just download manually at https://mips.helmholtz-muenchen.de/corum/download)
  3. TargetScan miRNA target predictions

I need to retire it, most of the data is more reliable through manual option. Still alive for demonstrating TargetScan.
"""

import urllib.request
import zipfile
from pathlib import Path

# Project root
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR = PROJECT_ROOT / "external_data"

# ============================================================================
# helpers
# ============================================================================

def download(url, dest, label=""):
    """Download a URL to a local file with progress."""
    if dest.exists():
        print(f"[skip] {label or dest.name} already exists")
        return
    print(f"[download] {label or url}")
    try:
        urllib.request.urlretrieve(url, str(dest))
        size_mb = dest.stat().st_size / 1e6
        print(f"-> {dest.name} ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"!! FAILED: {e}")


def unzip(zip_path, dest_dir):
    """Extract a zip file."""
    with zipfile.ZipFile(str(zip_path), 'r') as z:
        z.extractall(str(dest_dir))
    print(f"-> extracted to {dest_dir}")


# ============================================================================
# 1. HPA Subcellular Location
# ============================================================================
print("=" * 60)
print("1. HPA Subcellular Location (IF-based)")
print("=" * 60)
print()
print("Source: Human Protein Atlas v25")
print()

hpa_url = "https://www.proteinatlas.org/download/tsv/subcellular_location.tsv.zip"
hpa_zip = OUT_DIR / "subcellular_location.tsv.zip"
hpa_tsv = OUT_DIR / "subcellular_location.tsv"

download(hpa_url, hpa_zip, "HPA subcellular_location.tsv.zip")
if hpa_zip.exists() and not hpa_tsv.exists():
    unzip(hpa_zip, OUT_DIR)
print()


# ============================================================================
# 2. CORUM Protein Complexes - doesn't work
# ============================================================================
print("=" * 60)
print("2. CORUM Protein Complex Membership")
print("=" * 60)
print()
print("   Source: CORUM 5.0 (Helmholtz Munich)")
print()

# CORUM provides a downloadable zip with TSV files.
# The core set is "coreComplexes.txt" (tab-separated).
# This part doesn't work, CORUM doesn't seem to have programmatic access to the files. Added manually
corum_url = "https://mips.helmholtz-muenchen.de/corum/download/coreComplexes.txt.zip"
corum_zip = OUT_DIR / "coreComplexes.txt.zip"
corum_tsv = OUT_DIR / "coreComplexes.txt"

download(corum_url, corum_zip, "CORUM coreComplexes.txt.zip")
if corum_zip.exists() and not corum_tsv.exists():
    try:
        unzip(corum_zip, OUT_DIR)
    except Exception as e:
        print(f"    !! Unzip failed: {e}")

corum_alt_url = "https://mips.helmholtz-muenchen.de/corum/download/coreComplexes.txt"
if not corum_tsv.exists() and not corum_zip.exists():
    print("Trying alternative URL")
    download(corum_alt_url, corum_tsv, "CORUM coreComplexes.txt (alt)")
print()


# ============================================================================
# 3. TargetScan miRNA Target Predictions
# ============================================================================
print("=" * 60)
print("3. TargetScan Conserved miRNA Target Site Counts")
print("=" * 60)
print()
print("Source: TargetScan 8.0 (targetscan.org)")
print()

ts_url = (
    "https://www.targetscan.org/vert_80/vert_80_data_download/Summary_Counts.default_predictions.txt.zip"
)
ts_zip = OUT_DIR / "Summary_Counts.default_predictions.txt.zip"
ts_tsv = OUT_DIR / "Summary_Counts.default_predictions.txt"

download(ts_url, ts_zip, "TargetScan Summary_Counts.zip")
if ts_zip.exists() and not ts_tsv.exists():
    try:
        unzip(ts_zip, OUT_DIR)
    except Exception as e:
        print(f"!! Unzip failed: {e}")

# Fallback
if not ts_tsv.exists():
    ts_url_72 = (
        "https://www.targetscan.org/vert_72/vert_72_data_download/Summary_Counts.default_predictions.txt.zip"
    )
    ts_zip_72 = OUT_DIR / "Summary_Counts_v72.txt.zip"
    print("  Trying TargetScan 7.2 fallback...")
    download(ts_url_72, ts_zip_72, "TargetScan 7.2 Summary_Counts.zip")
    if ts_zip_72.exists():
        try:
            unzip(ts_zip_72, OUT_DIR)
        except Exception:
            print(f"!! Unzip failed: {e}")

# Get the Ensembl->Entrez mapping
gene_info_url = (
    "https://www.targetscan.org/vert_80/vert_80_data_download/"
    "Gene_info.txt.zip"
)
gi_zip = OUT_DIR / "Gene_info.txt.zip"
gi_tsv = OUT_DIR / "Gene_info.txt"

if not ts_tsv.exists():
    print("\n NOTE: Download manually.")
else:
    download(gene_info_url, gi_zip, "TargetScan Gene_info.txt.zip")
    if gi_zip.exists() and not gi_tsv.exists():
        try:
            unzip(gi_zip, OUT_DIR)
        except Exception:
            pass


# ============================================================================
# 4. Ensembl-to-Entrez ID mapping (for TargetScan)
# ============================================================================
print("=" * 60)
print("4. Ensembl-to-Entrez Gene ID Mapping")
print("=" * 60)
print()

# BioMart REST query for Ensembl -> Entrez mapping
biomart_url = (
    "https://www.ensembl.org/biomart/martservice?"
    "query=%3C%3Fxml%20version%3D%221.0%22%20encoding%3D%22UTF-8%22%3F%3E"
    "%3C!DOCTYPE%20Query%3E%3CQuery%20virtualSchemaName%3D%22default%22%20"
    "formatter%3D%22TSV%22%20header%3D%221%22%20uniqueRows%3D%221%22%3E"
    "%3CDataset%20name%3D%22hsapiens_gene_ensembl%22%20interface%3D%22default%22%3E"
    "%3CAttribute%20name%3D%22ensembl_gene_id%22%2F%3E"
    "%3CAttribute%20name%3D%22entrezgene_id%22%2F%3E"
    "%3CAttribute%20name%3D%22hgnc_symbol%22%2F%3E"
    "%3C%2FDataset%3E%3C%2FQuery%3E"
)
biomart_tsv = OUT_DIR / "ensembl_entrez_symbol_map.tsv"

download(biomart_url, biomart_tsv, "BioMart Ensembl->Entrez->Symbol mapping")

# ============================================================================
# Summary
# ============================================================================
print("=" * 60)
print("Download Summary")
print("=" * 60)
expected = {
    "HPA subcellular":    hpa_tsv,
    "CORUM complexes":    corum_tsv,
    "TargetScan counts":  ts_tsv,
    "Ensembl->Entrez map": biomart_tsv,
}

all_ok = True
for name, path in expected.items():
    status = "OK" if path.exists() else "x MISSING"
    if not path.exists():
        all_ok = False
    print(f"{status:12s}  {name:25s}  {path}")

print()
if all_ok:
    print("All files downloaded successfully!")
else:
    print("Some files are missing.")
