"""
Script for downloading encode .bed data

"""


import pandas as pd
import urllib.request
from pathlib import Path
from src.config import EXT_DIR

meta = pd.read_csv(EXT_DIR / "encode_eclip_metadata.tsv", sep="\t", low_memory=False)

TARGET_RBPS = {"ELAVL1", "HNRNPA1", "PUM2", "ZC3H12A", "RBFOX2", "IGF2BP1"}
OUT_DIR = EXT_DIR / "eclip_beds"


beds = meta[
    meta["Output type"].str.contains("peaks", na=False) &
    meta["Biosample term name"].str.contains("K562", na=False) &
    meta["File download URL"].str.endswith(".bed.gz", na=False)
].copy()

beds["rbp"] = beds["Experiment target"].str.split("-").str[0].str.upper()
beds = beds[beds["rbp"].isin(TARGET_RBPS)]


print(f"Found {len(beds)} files for {beds['rbp'].unique()}")

for _, row in beds.iterrows():
    url = row["File download URL"]
    rbp = row["rbp"]
    dest = OUT_DIR / f"{rbp}_{Path(url).name}"
    if not dest.exists():
        print(f"Downloading {rbp}...")
        urllib.request.urlretrieve(url, dest)
print(meta["Output type"].unique())
print("---")
print(meta["Experiment target"].unique()[:20])
print("---")
print(meta["Biosample term name"].unique())
print("Done")
print(list(OUT_DIR.iterdir()))
