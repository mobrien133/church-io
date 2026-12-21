"""Phase 3: housing-allowance shifts with the opt-out share applied as a mixture.

Run exactly as before:
    python phase3_allowance.py "E:\\Storage\\Google Drive\\churchio\\usa_00003.csv"

It writes ONE small file, phase3_allowance.json, with summary rows only. Send that file back.

What changed from phase 2. The earlier script scaled every minister's earnings by the allowance times (1 - opt-out share).
This one treats the opt-out share as a share of ministers: that share keeps its earnings, and the rest have the allowance
added or removed in full. Medians differ under the two treatments, and the mixture is the one the assumption describes.
It reports both, for two definitions of minister: clergy alone (OCC 2040) and clergy with other religious workers
(OCC 2040, 2050, 2060 or OCCSOC 21-20xx), which is the definition the earlier steps used.
"""
import csv
import gzip
import json
import sys
import numpy as np
import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else "usa_00003.csv"
OUT = "phase3_allowance.json"

# ---------- 1. Open the file (same detection as the earlier script) ----------
with open(PATH, "rb") as fh:
    raw = fh.read(4000)
is_gzip = raw[:2] == b"\x1f\x8b"
if is_gzip:
    with gzip.open(PATH, "rb") as fh:
        raw = fh.read(4000)
first_line = raw.decode("utf-8-sig", errors="replace").splitlines()[0]
try:
    sep = csv.Sniffer().sniff(first_line, delimiters=",;\t|").delimiter
except csv.Error:
    sep = ","
opts = dict(sep=sep, compression="gzip" if is_gzip else None, encoding="utf-8-sig", low_memory=False)


def clean(name):
    return str(name).strip().strip('"').strip("'").upper()


actual = list(pd.read_csv(PATH, nrows=0, **opts).columns)
lookup = {clean(c): c for c in actual}
want = ["STRATA", "CLUSTER", "PERWT", "AGE", "SCHOOL", "EDUCD", "DEGFIELD", "DEGFIELDD", "EMPSTAT", "LABFORCE",
        "OCC", "OCCSOC", "UHRSWORK", "INCWAGE", "INCEARN"]
missing = [c for c in want if c not in lookup]
print("gzip:", is_gzip, "| delimiter:", repr(sep), "| missing columns:", missing)
need = {"PERWT", "AGE", "SCHOOL", "EDUCD", "DEGFIELD", "EMPSTAT", "LABFORCE", "OCC", "INCEARN"}
if need - set(lookup):
    sys.exit(f"Stopping: the file lacks {sorted(need - set(lookup))}.")
use = [lookup[c] for c in want if c in lookup]
HAVE_DESIGN = "STRATA" in lookup and "CLUSTER" in lookup

# ---------- 2. Read in chunks; keep community/social service workers and theology or social work degree holders ----------
parts, design, n_rows, ages = [], [], 0, {}
for ch in pd.read_csv(PATH, usecols=use, chunksize=1_000_000, **opts):
    ch.columns = [clean(c) for c in ch.columns]
    occsoc = ch["OCCSOC"].astype(str).str.strip() if "OCCSOC" in ch else None
    for c in ch.columns:
        if c != "OCCSOC":
            ch[c] = pd.to_numeric(ch[c], errors="coerce")
    if occsoc is not None:
        ch["OCCSOC"] = occsoc
    n_rows += len(ch)
    for a, k in ch["AGE"].value_counts().items():
        ages[a] = ages.get(a, 0) + int(k)
    if HAVE_DESIGN:
        design.append(ch[["STRATA", "CLUSTER"]].drop_duplicates())
    keep = ch["DEGFIELD"].isin([48, 49])
    parts.append(ch[keep])
d = pd.concat(parts, ignore_index=True)
age_min, age_max = int(min(ages)), int(max(ages))
print(f"rows in file: {n_rows:,} | ages {age_min}-{age_max} | rows kept: {len(d):,}")
if HAVE_DESIGN:
    design = pd.concat(design).drop_duplicates()
    NH = design.groupby("STRATA").size()
    print(f"survey design: {len(NH):,} strata, {len(design):,} clusters")

def wq(v, w, q):
    v = np.asarray(v, float); w = np.asarray(w, float)
    m = ~np.isnan(v); v, w = v[m], w[m]
    o = np.argsort(v); c = np.cumsum(w[o])
    return float(v[o][min(np.searchsorted(c, q * c[-1]), len(v) - 1)])


L = d[d["AGE"].between(25, 34) & (d["LABFORCE"] == 2) & (d["SCHOOL"] == 1)].copy()
soc = L["OCCSOC"].astype(str).str.startswith("2120") if "OCCSOC" in L else False
MIN = {"clergy and other religious workers": (L["OCC"].isin([2040, 2050, 2060])) | soc,
       "clergy and other religious workers (as in earlier steps)": (L["OCC"] == 2040) | soc,
       "clergy only (2040)": L["OCC"] == 2040}
GROUPS = {"BA field 49 (theology)": (L["EDUCD"] == 101) & (L["DEGFIELD"] == 49),
          "BA field 48 (phil/relig)": (L["EDUCD"] == 101) & (L["DEGFIELD"] == 48),
          "Grad, BA field 49": L["EDUCD"].between(114, 116) & (L["DEGFIELD"] == 49)}
rows = []
for mname, mm in MIN.items():
    for gname, m in GROUPS.items():
        t = L[m]
        if len(t) < 30:
            continue
        cl = mm[m].to_numpy(bool); earn = t["INCEARN"].to_numpy(float); w0 = t["PERWT"].to_numpy(float)
        if cl.sum() == 0:
            continue
        actual = float(w0[cl].sum() / w0.sum())
        targets = [None] if gname != "Grad, BA field 49" else [None, 0.5, 0.6, 0.7, 0.8, 0.9]
        for target in targets:
            w = w0.copy()
            if target is not None:
                w[cl] *= (target / (1 - target)) * w0[~cl].sum() / w0[cl].sum()
            b = wq(earn, w, .5)
            for s in [0.15, 0.30, 0.50]:
                for opt in [0.0, 0.2, 4 / 15, 1 / 3]:
                    x = s * (1 - opt)
                    ww = np.concatenate([w[~cl], w[cl] * (1 - opt), w[cl] * opt])
                    up_mix = wq(np.concatenate([earn[~cl], earn[cl] * (1 + s), earn[cl]]), ww, .5)
                    dn_mix = wq(np.concatenate([earn[~cl], earn[cl] / (1 + s), earn[cl]]), ww, .5)
                    up_att = wq(np.where(cl, earn * (1 + x), earn), w, .5)
                    dn_att = wq(np.where(cl, earn / (1 + x), earn), w, .5)
                    naive = wq(np.concatenate([earn[~cl], earn[cl] * (2 + s), earn[cl]]), ww, .5)
                    rows.append(dict(minister=mname, group=gname, n=len(t), n_minister=int(cl.sum()), share_actual=actual,
                                     share_used=actual if target is None else target, allowance=s, opt_out=round(opt, 4),
                                     base_median=b, up_mix=up_mix / b - 1, dn_mix=dn_mix / b - 1, up_att=up_att / b - 1,
                                     dn_att=dn_att / b - 1, w2_base_netted_to_w2=b / up_mix - 1, w2_base_netted=up_mix,
                                     w2_base_naive_sum=naive, sum_to_netted=up_mix / naive - 1, sum_to_w2=b / naive - 1))
D = pd.DataFrame(rows)
o = D[np.isclose(D.share_used, D.share_actual) & np.isclose(D.opt_out, 0.3333)].copy()
for c in ["up_mix", "dn_mix", "up_att", "dn_att"]:
    o[c] = (100 * o[c]).round(2)
print(o[["minister", "group", "n_minister", "share_actual", "allowance", "up_mix", "up_att", "dn_mix", "dn_att"]].round(3).to_string(index=False))
json.dump(dict(file=dict(rows=n_rows, age_min=age_min, age_max=age_max), allowance=json.loads(D.to_json(orient="records"))),
          open(OUT, "w"), indent=1)
print(f"\nWrote {OUT}. Send that one file back.")
