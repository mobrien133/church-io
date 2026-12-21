"""Field-placement summary from the IPUMS USA extract usa_00003.csv (ACS 2019-23, ages 25-34).

Reads the microdata and writes one small table, field_placement_summary.csv, with no person-level rows:
weighted counts and median earnings by degree field, education level, labor-force status and occupation code.
Send that CSV back; the microdata stays where it is.

Run in Google Colab (the file is already in your Drive):
    from google.colab import drive; drive.mount('/content/drive')
    then set PATH below to the file's location and run this cell.
Or run locally:  python field_placement_extract.py /path/to/usa_00003.csv

Version 2: detects a gzip file saved under a .csv name, detects the delimiter, and matches column names
whatever their case, quoting or spacing. It prints what it found so a mismatch can be diagnosed.
"""
import csv
import gzip
import io
import sys
import numpy as np
import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/content/drive/MyDrive/usa_00003.csv"
OUT = "field_placement_summary.csv"

# 1. What kind of file is this?
with open(PATH, "rb") as fh:
    raw = fh.read(4000)
is_gzip = raw[:2] == b"\x1f\x8b"
if is_gzip:
    with gzip.open(PATH, "rb") as fh:
        raw = fh.read(4000)
text = raw.decode("utf-8-sig", errors="replace")
first_line = text.splitlines()[0]
print("gzip-compressed:", is_gzip)
print("first line of file:", first_line[:400])
try:
    sep = csv.Sniffer().sniff(first_line, delimiters=",;\t|").delimiter
except csv.Error:
    sep = ","
print("delimiter:", repr(sep))

opts = dict(sep=sep, compression="gzip" if is_gzip else None, encoding="utf-8-sig", low_memory=False)


def clean(name):
    return str(name).strip().strip('"').strip("'").upper()


actual = list(pd.read_csv(PATH, nrows=0, **opts).columns)
lookup = {clean(c): c for c in actual}
want = ["AGE", "EDUCD", "DEGFIELD", "DEGFIELDD", "SCHOOL", "LABFORCE", "EMPSTAT", "OCC", "INCEARN", "PERWT"]
use = [lookup[c] for c in want if c in lookup]
missing = [c for c in want if c not in lookup]
print("columns in file:", len(actual), "| matched:", [clean(c) for c in use], "| missing:", missing)
need = {"AGE", "EDUCD", "DEGFIELD", "OCC", "PERWT"}
if need - set(lookup):
    sys.exit(f"Stopping: the file lacks {sorted(need - set(lookup))}. It may not be the ACS extract. "
             f"Columns found: {[clean(c) for c in actual][:60]}")

# 2. Keep ages 25-34 with a theology (49) or public affairs/social work (54) degree
parts = []
for ch in pd.read_csv(PATH, usecols=use, chunksize=1_000_000, **opts):
    ch.columns = [clean(c) for c in ch.columns]
    for c in ch.columns:
        ch[c] = pd.to_numeric(ch[c], errors="coerce")
    parts.append(ch[ch["AGE"].between(25, 34) & ch["DEGFIELD"].isin([49, 54])])
d = pd.concat(parts, ignore_index=True)
print("rows kept (ages 25-34, degree field 49 or 54):", len(d))

d["field"] = np.where(d["DEGFIELD"] == 49, "49 theology", "54 public affairs/social work")
d["detail"] = d["DEGFIELDD"] if "DEGFIELDD" in d else -1
d["level"] = np.select([d["EDUCD"] == 101, d["EDUCD"] >= 114], ["bachelor's only", "graduate degree"], "other")
d["enrolled"] = (d["SCHOOL"] == 2).astype(int) if "SCHOOL" in d else -1
for c in ["LABFORCE", "EMPSTAT", "INCEARN"]:
    if c not in d:
        d[c] = np.nan


def wmed(v, w):
    m = ~np.isnan(np.asarray(v, float))
    v = np.asarray(v, float)[m]; w = np.asarray(w, float)[m]
    if len(v) == 0:
        return np.nan
    o = np.argsort(v); c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


# 3. One summary row per field x detail x level x enrolment x labor-force status x occupation
rows = []
keys = ["field", "detail", "level", "enrolled", "LABFORCE", "EMPSTAT", "OCC"]
for k, g in d.groupby(keys, dropna=False):
    rows.append(dict(zip(keys, k), n=len(g), weighted=float(g["PERWT"].sum()),
                     median_earn=wmed(g["INCEARN"], g["PERWT"]) if len(g) >= 10 else np.nan))
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print("wrote", OUT, "with", len(out), "rows")
print(out.groupby(["field", "detail", "level"]).n.sum())
