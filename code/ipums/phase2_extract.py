"""Phase 2 summaries from the IPUMS USA extract usa_00003.csv (ACS 2019-23).

Run exactly as before:
    python phase2_extract.py "E:\\Storage\\Google Drive\\churchio\\usa_00003.csv"

It writes ONE small file next to where you run it, phase2_results.json, holding four summary tables and
no person-level rows. Send that file back; the microdata stays where it is.

  A. occ_credential   Earnings by occupation and credential (the appeal at 91 FR 40186-87): clergy, religious
                      workers and social work occupations, high school vs bachelor's vs graduate degree.
  B. premium_reg      The same comparison holding age and hours fixed (weighted regression of log earnings).
  C. placement        Field-placement shares with standard errors that use the survey design (STRATA, CLUSTER).
  D. allowance        Housing-allowance shifts at three opt-out shares and at higher clergy shares.
"""
import csv
import gzip
import json
import sys
import numpy as np
import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else "usa_00003.csv"
OUT = "phase2_results.json"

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
    keep = ch["OCC"].between(2001, 2060) | ch["DEGFIELD"].isin([48, 49, 54])
    parts.append(ch[keep])
d = pd.concat(parts, ignore_index=True)
age_min, age_max = int(min(ages)), int(max(ages))
print(f"rows in file: {n_rows:,} | ages {age_min}-{age_max} | rows kept: {len(d):,}")
if HAVE_DESIGN:
    design = pd.concat(design).drop_duplicates()
    NH = design.groupby("STRATA").size()
    print(f"survey design: {len(NH):,} strata, {len(design):,} clusters")
for c in ["DEGFIELDD", "UHRSWORK", "INCWAGE"]:
    if c not in d:
        d[c] = np.nan
if "OCCSOC" not in d:
    d["OCCSOC"] = ""

d["not_enrolled"] = d["SCHOOL"] == 1
d["employed"] = d["EMPSTAT"] == 1
d["inlf"] = d["LABFORCE"] == 2
d["cred"] = np.select(
    [d["EDUCD"].between(62, 64), d["EDUCD"].between(65, 71), d["EDUCD"].between(81, 83), d["EDUCD"] == 101,
     d["EDUCD"].between(114, 116)],
    ["1 high school", "2 some college", "3 associate", "4 bachelor's", "5 graduate"], "0 less than high school")
OCCS = {
    "clergy (2040)": d["OCC"] == 2040,
    "religious workers (2040, 2050, 2060)": d["OCC"].isin([2040, 2050, 2060]),
    "social workers (2011-2014)": d["OCC"].between(2011, 2014),
    "social work, broad (2001-2016, 2025)": d["OCC"].between(2001, 2016) | (d["OCC"] == 2025),
    "community and social service, all (2001-2060)": d["OCC"].between(2001, 2060),
}
FIELDS = {"any field": pd.Series(True, index=d.index), "theology (4901)": d["DEGFIELDD"] == 4901,
          "theology and religious vocations (49)": d["DEGFIELD"] == 49, "social work (5404)": d["DEGFIELDD"] == 5404}
AGES = {"25-34": d["AGE"].between(25, 34)}
if age_min < 25 or age_max > 34:
    AGES["35-64"] = d["AGE"].between(35, 64)
    AGES["25-64"] = d["AGE"].between(25, 64)
HOURS = {"all hours": pd.Series(True, index=d.index), "35+ hours": d["UHRSWORK"] >= 35}


def wq(v, w, q):
    v = np.asarray(v, float); w = np.asarray(w, float)
    m = ~np.isnan(v); v, w = v[m], w[m]
    if len(v) == 0:
        return None
    o = np.argsort(v); c = np.cumsum(w[o])
    return float(v[o][min(np.searchsorted(c, q * c[-1]), len(v) - 1)])


MIN_N = 10   # no medians for cells smaller than this

# ---------- A. Earnings by occupation and credential ----------
A = []
base = d["employed"] & d["not_enrolled"]
for an, am in AGES.items():
    for hn, hm in HOURS.items():
        for on, om in OCCS.items():
            for fn, fm in FIELDS.items():
                for cr, g in d[base & am & hm & om & fm].groupby("cred"):
                    if fn != "any field" and cr < "4":
                        continue
                    r = dict(ages=an, hours=hn, occupation=on, degree_field=fn, credential=cr, n=len(g),
                             weighted=float(g["PERWT"].sum()))
                    if len(g) >= MIN_N:
                        pos = g[g["INCEARN"] > 0]
                        r.update(median_earn=wq(g["INCEARN"], g["PERWT"], .5), p25_earn=wq(g["INCEARN"], g["PERWT"], .25),
                                 p75_earn=wq(g["INCEARN"], g["PERWT"], .75),
                                 median_earn_positive=wq(pos["INCEARN"], pos["PERWT"], .5), n_positive=len(pos),
                                 median_wage=wq(g["INCWAGE"], g["PERWT"], .5), median_hours=wq(g["UHRSWORK"], g["PERWT"], .5),
                                 mean_age=float(np.average(g["AGE"], weights=g["PERWT"])))
                    A.append(r)
A = pd.DataFrame(A)
print("\nA. Median earnings, ages 25-34, all hours, any degree field")
show = A[(A.ages == "25-34") & (A.hours == "all hours") & (A.degree_field == "any field")]
print(show.pivot_table(index="occupation", columns="credential", values="median_earn", aggfunc="first").round(0).to_string())
print(show.pivot_table(index="occupation", columns="credential", values="n", aggfunc="first").to_string())

# ---------- B. Credential premium within occupation, holding age and hours fixed ----------
B = []
for an, am in AGES.items():
    for on, om in OCCS.items():
        g = d[base & am & om & (d["INCEARN"] > 0) & (d["UHRSWORK"] > 0) & (d["cred"] >= "1")]
        if len(g) < 100:
            continue
        y = np.log(g["INCEARN"].to_numpy(float)); w = g["PERWT"].to_numpy(float)
        levels = ["2 some college", "3 associate", "4 bachelor's", "5 graduate"]
        X = np.column_stack([np.ones(len(g))] + [(g["cred"] == lv).to_numpy(float) for lv in levels] +
                            [g["AGE"].to_numpy(float), g["AGE"].to_numpy(float) ** 2, np.log(g["UHRSWORK"].to_numpy(float))])
        XtW = X.T * w
        bread = np.linalg.pinv(XtW @ X)
        beta = bread @ (XtW @ y)
        e = y - X @ beta
        meat = (X.T * (w * e) ** 2) @ X
        V = bread @ meat @ bread * len(g) / (len(g) - X.shape[1])
        se = np.sqrt(np.diag(V))
        for j, lv in enumerate(levels, start=1):
            B.append(dict(ages=an, occupation=on, credential=lv, reference="high school", n=len(g),
                          n_credential=int((g["cred"] == lv).sum()), log_premium=float(beta[j]), se=float(se[j]),
                          pct_premium=float(100 * (np.exp(beta[j]) - 1))))
        # graduate over bachelor's
        c = np.zeros(X.shape[1]); c[4] = 1; c[3] = -1
        B.append(dict(ages=an, occupation=on, credential="5 graduate", reference="bachelor's", n=len(g),
                      n_credential=int((g["cred"] == "5 graduate").sum()), log_premium=float(c @ beta),
                      se=float(np.sqrt(c @ V @ c)), pct_premium=float(100 * (np.exp(c @ beta) - 1))))
B = pd.DataFrame(B)
if len(B):
    print("\nB. Premium over the next credential down, age and hours held fixed (percent), ages 25-34")
    print(B[(B.ages == "25-34") & (((B.credential == "4 bachelor's") & (B.reference == "high school")) |
                                   (B.reference == "bachelor's"))][["occupation", "credential", "reference", "n_credential",
                                                                    "pct_premium", "se"]].round(3).to_string(index=False))

# ---------- C. Placement shares with design-based standard errors ----------
NARROW = {4901: d["OCC"] == 2040, 5404: d["OCC"].between(2011, 2014)}
BROAD = {4901: d["OCC"].isin([2040, 2050, 2060]), 5404: d["OCC"].between(2001, 2016) | (d["OCC"] == 2025)}
CSS = d["OCC"].between(2001, 2060)
LEVEL = {"bachelor's only": d["EDUCD"] == 101, "graduate degree": d["EDUCD"].between(114, 116)}
young = d["AGE"].between(25, 34) & d["employed"] & d["not_enrolled"]


def lin(dom, y):
    """Share of y in domain dom and its linearized values (zero outside the domain)."""
    w = d["PERWT"].to_numpy(float) * dom.to_numpy(float)
    W = w.sum(); p = float((w * y.to_numpy(float)).sum() / W)
    return p, w * (y.to_numpy(float) - p) / W, int(dom.sum())


def design_se(z):
    if not HAVE_DESIGN:
        return None
    t = pd.DataFrame(dict(h=d["STRATA"], c=d["CLUSTER"], z=z))
    t = t[t.z != 0].groupby(["h", "c"]).z.sum().reset_index()
    s = t.groupby("h").z.agg(["sum", lambda x: (x ** 2).sum()]); s.columns = ["s1", "s2"]
    n = NH.reindex(s.index).to_numpy(float)
    ok = n > 1
    return float(np.sqrt((n[ok] / (n[ok] - 1) * (s.s2.to_numpy()[ok] - s.s1.to_numpy()[ok] ** 2 / n[ok])).sum()))


Cc = []
for ln, lm in LEVEL.items():
    for dn in ["narrow", "broad", "common (2001-2060)"]:
        res = {}
        for f in (4901, 5404):
            dom = young & lm & (d["DEGFIELDD"] == f)
            y = {"narrow": NARROW[f], "broad": BROAD[f], "common (2001-2060)": CSS}[dn]
            p, z, n = lin(dom, y)
            res[f] = (p, z, n)
            Cc.append(dict(level=ln, definition=dn, group="theology" if f == 4901 else "social work", n=n, share=p,
                           se_srs=float(np.sqrt(p * (1 - p) / n)), se_design=design_se(z)))
        diff = res[5404][0] - res[4901][0]
        srs = float(np.sqrt(sum(res[f][0] * (1 - res[f][0]) / res[f][2] for f in res)))
        Cc.append(dict(level=ln, definition=dn, group="gap (social work minus theology)", n=res[4901][2] + res[5404][2],
                       share=diff, se_srs=srs, se_design=design_se(res[5404][1] - res[4901][1])))
Cc = pd.DataFrame(Cc)
if HAVE_DESIGN:
    Cc["design_effect"] = (Cc.se_design / Cc.se_srs) ** 2
    Cc["z_design"] = np.where(Cc.group.str.startswith("gap"), Cc.share / Cc.se_design, np.nan)
print("\nC. Placement shares and gaps")
print(Cc.round(4).to_string(index=False))

# ---------- D. Housing-allowance shifts: opt-out shares and clergy shares ----------
L = d[d["AGE"].between(25, 34) & d["inlf"] & d["not_enrolled"]].copy()
L["clergy"] = (L["OCC"] == 2040) | L["OCCSOC"].astype(str).str.startswith("2120")
GROUPS = {"BA field 49 (theology)": (L["EDUCD"] == 101) & (L["DEGFIELD"] == 49),
          "BA field 48 (phil/relig)": (L["EDUCD"] == 101) & (L["DEGFIELD"] == 48),
          "Grad, BA field 49": L["EDUCD"].between(114, 116) & (L["DEGFIELD"] == 49)}
D = []
for gname, m in GROUPS.items():
    t = L[m]
    if len(t) < 30:
        continue
    cl = t["clergy"].to_numpy(bool); earn = t["INCEARN"].to_numpy(float); w0 = t["PERWT"].to_numpy(float)
    actual = float(w0[cl].sum() / w0.sum())
    targets = [None] if gname != "Grad, BA field 49" else [None, 0.5, 0.6, 0.7, 0.8, 0.9]
    for target in targets:
        w = w0.copy()
        if target is not None:   # reweight clergy so that they are the target share of the group
            w[cl] *= (target / (1 - target)) * w0[~cl].sum() / w0[cl].sum()
        b = wq(earn, w, .5)
        for s in [0.15, 0.30, 0.50]:
            for opt in [0.0, 0.2, 4 / 15, 1 / 3]:
                x = s * (1 - opt)
                up = wq(np.where(cl, earn * (1 + x), earn), w, .5)
                dn = wq(np.where(cl, earn / (1 + x), earn), w, .5)
                # W-2-only base: clergy who pay self-employment tax would report (1+s)W once the allowance is netted in
                v = np.concatenate([earn[~cl], earn[cl] * (1 + s), earn[cl]])
                ww = np.concatenate([w[~cl], w[cl] * (1 - opt), w[cl] * opt])
                net = wq(v, ww, .5)
                D.append(dict(group=gname, n=len(t), n_clergy=int(cl.sum()), clergy_share_actual=actual,
                              clergy_share_used=actual if target is None else target, allowance=s, opt_out=round(opt, 4),
                              base_median=b, up_pct=up / b - 1, dn_pct=dn / b - 1, w2_base_netted_to_w2=b / net - 1))
D = pd.DataFrame(D)
print("\nD. Allowance shifts at the observed clergy share (percent change in the group median)")
if len(D):
    o = D[D.clergy_share_used == D.clergy_share_actual].copy()
    o[["up_pct", "dn_pct", "w2_base_netted_to_w2"]] *= 100
    print(o[["group", "allowance", "opt_out", "up_pct", "dn_pct", "w2_base_netted_to_w2"]].round(2).to_string(index=False))


def recs(t):
    return json.loads(t.to_json(orient="records")) if len(t) else []


json.dump(dict(file=dict(rows=n_rows, age_min=age_min, age_max=age_max, kept=len(d), design=bool(HAVE_DESIGN)),
               occ_credential=recs(A), premium_reg=recs(B), placement=recs(Cc), allowance=recs(D)),
          open(OUT, "w"), indent=1)
print(f"\nWrote {OUT}. Send that one file back.")
