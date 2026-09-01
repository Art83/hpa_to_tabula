"""
Tep 3: External database feature extraction for RNA-protein discordance prediction.

Parses reference files downloaded either manually or through designated script into
gene-level features that can be merged with the master feature matrix.

Note: main key is ensembl_id (ENSG).
"""
from src.config import EXT_DIR
from src.external_features import build_external_features

out_path = EXT_DIR / "external_features.csv"

df = build_external_features(
        external_dir=EXT_DIR,
        output_path=out_path,
)

print("\n" + "=" * 60)
print("Feature summary:")
print("=" * 60)
for col in df.columns:
    if col == "ensembl_id":
        continue
    s = df[col]
    if s.dtype in ('int64', 'float64', 'int32', 'float32'):
        print(f"{col:30s}  non-null: {s.notna().sum():6d}  "
                f"mean={s.mean():.3f}  median={s.median():.3f}")
    else:
        print(f"{col:30s}  non-null: {s.notna().sum():6d}  "
                f"unique: {s.nunique()}")