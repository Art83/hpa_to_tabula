"""
Parsing the sORFs.org SQL dump and extract human 5'UTR entries as CSV.

Download the dump first (Complete data comes as a big sql dataset ~31Gb - tables: Sorf, ReSpin):
    https://bbixdb.ugent.be/sorfs/1_CompleteDB.sql
"""

import pandas as pd
import sqlalchemy as sa


OUT_CSV_SORF = "sorfs_human_5utr.csv"
OUT_CSV_RESPIN = "respin.csv"


eng = sa.create_engine("mysql+pymysql://[usr]:[psw]@localhost/sorf")

uorf = pd.read_sql(sa.text("""
    SELECT * FROM Sorf
    WHERE species = 'human'
    AND gene_id IS NOT NULL
    AND annotation = '5UTR'
    """), eng)


respin = pd.read_sql(sa.text("""
    SELECT s.gene_id AS ensembl_id,
           COUNT(DISTINCT s.sorf_id) AS n_ms_validated_uorfs,
           MAX(r.sorf_conf)          AS best_sorf_conf
    FROM ReSpin r JOIN Sorf s ON s.sorf_id = r.sorf_id
    WHERE s.species LIKE :sp AND s.annotation LIKE :ann
      AND s.gene_id IS NOT NULL
      AND r.sorf_conf > r.prot_conf
      AND r.sorf_conf >= 95
    GROUP BY s.gene_id
"""), eng, params={"sp": "%uman%", "ann": "%5%UTR%"})

uorf.to_csv(OUT_CSV_SORF, index=False)
respin.to_csv(OUT_CSV_RESPIN, index=False)




