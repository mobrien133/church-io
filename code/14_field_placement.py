"""Step 14. Where theology and social work graduates work (ACS 2019-23, ages 25-34): field-placement shares.

Population: bachelor's field of degree is theology and religious vocations (DEGFIELDD 4901) or social work (DEGFIELDD 5404),
not enrolled (SCHOOL 1), by education level: bachelor's only (EDUCD 101) or a graduate degree (EDUCD 114-116). The ACS
records the field of the bachelor's degree only, so the graduate rows are holders of a theology or social work bachelor's
who later earned any graduate degree. Person-weighted (PERWT).

In-field definitions, Census 2018 occupation codes (OCC), applied to the employed (EMPSTAT 1):
  narrow         theology: clergy (2040); social work: social workers (2011-2014)
  broad          theology: adds directors of religious activities and education (2050) and other religious workers (2060);
                 social work: adds counselors (2001-2006), probation officers and correctional treatment specialists (2015),
                 social and human service assistants (2016) and other community and social service specialists (2025)
  community and social service    any of codes 2001-2060, for both fields

The IPUMS microdata are not redistributed. If the extract is present (data/raw/ipums/usa_00003.csv or .csv.gz) the cell
counts are rebuilt from it; the collapsed counts are committed in data/acs/acs_field_placement.csv and are used otherwise.
The clergy share in step 2 (20.8 percent) is the broad religious-worker group over the labor force; this step reports
clergy and the broader group separately over the employed.
"""
import numpy as np
import pandas as pd
import config as C
from common import save

OUT = C.ACS / "acs_field_placement.csv"
KEYS = ["detail", "level", "enrolled", "LABFORCE", "EMPSTAT", "OCC"]
NARROW = {4901: {2040}, 5404: {2011, 2012, 2013, 2014}}
BROAD = {4901: {2040, 2050, 2060}, 5404: set(range(2001, 2017)) | {2025}}
CSS = set(range(2001, 2061))
NAMES = {4901: "Theology", 5404: "Social work"}


def cells_from_microdata(path):
    use = ["AGE", "EDUCD", "DEGFIELD", "DEGFIELDD", "SCHOOL", "LABFORCE", "EMPSTAT", "OCC", "PERWT"]
    parts = []
    for ch in pd.read_csv(path, usecols=use, chunksize=1_000_000, low_memory=False):
        parts.append(ch[ch.AGE.between(25, 34) & ch.DEGFIELDD.isin([4901, 5404])])
    d = pd.concat(parts, ignore_index=True)
    d["detail"] = d.DEGFIELDD
    d["level"] = np.select([d.EDUCD == 101, d.EDUCD >= 114], ["bachelor's only", "graduate degree"], "other")
    d["enrolled"] = (d.SCHOOL == 2).astype(int)
    return d.groupby(KEYS).agg(n=("PERWT", "size"), weighted=("PERWT", "sum")).reset_index()


def collapse(cells):
    """Cell counts (one row per occupation) -> one row per field and level."""
    cells = cells[cells.detail.isin([4901, 5404]) & cells.level.isin(["bachelor's only", "graduate degree"])]
    rows = []
    for (det, lev), g in cells.groupby(["detail", "level"]):
        ne = g[g.enrolled == 0]; lf = ne[ne.LABFORCE == 2]; emp = ne[ne.EMPSTAT == 1]
        cnt = lambda codes: (int(emp[emp.OCC.isin(codes)].n.sum()), float(emp[emp.OCC.isin(codes)].weighted.sum()))
        r = dict(detail=det, field=NAMES[det], level=lev, n_all=int(g.n.sum()), w_all=float(g.weighted.sum()),
                 n_not_enrolled=int(ne.n.sum()), w_not_enrolled=float(ne.weighted.sum()),
                 n_labor_force=int(lf.n.sum()), w_labor_force=float(lf.weighted.sum()),
                 n_employed=int(emp.n.sum()), w_employed=float(emp.weighted.sum()))
        for k, codes in [("narrow", NARROW[det]), ("broad", BROAD[det]), ("css", CSS)]:
            r[f"n_{k}"], r[f"w_{k}"] = cnt(codes)
        rows.append(r)
    return pd.DataFrame(rows)


local = [p for p in [C.IPUMS_EXTRACT, C.IPUMS_EXTRACT.with_suffix(""), C.RAW / "ipums" / "field_placement_summary.csv"] if p.exists()]
if local:
    src = local[0]
    cells = pd.read_csv(src) if src.name == "field_placement_summary.csv" else cells_from_microdata(src)
    collapse(cells).to_csv(OUT, index=False)
    print(f"rebuilt {OUT.relative_to(C.ROOT)} from {src.name}")
elif not OUT.exists():
    raise SystemExit("IPUMS extract not found and data/acs/acs_field_placement.csv is missing.")
else:
    print("IPUMS extract not present; using the committed counts in data/acs/acs_field_placement.csv.")

c = pd.read_csv(OUT)
t = pd.DataFrame(dict(
    field=c.field, level=c.level, n_employed=c.n_employed,
    in_labor_force=c.w_labor_force / c.w_not_enrolled, employed=c.w_employed / c.w_not_enrolled,
    unemployment_rate=1 - c.w_employed / c.w_labor_force,
    in_field_narrow=c.w_narrow / c.w_employed, in_field_broad=c.w_broad / c.w_employed,
    community_social_service=c.w_css / c.w_employed))
t["se_narrow"] = np.sqrt(t.in_field_narrow * (1 - t.in_field_narrow) / t.n_employed)   # simple-random-sample approximation
t["se_broad"] = np.sqrt(t.in_field_broad * (1 - t.in_field_broad) / t.n_employed)
print(t.round(3).to_string(index=False))
save(t, "field_placement.csv")
for lev in ["bachelor's only", "graduate degree"]:
    a = t[(t.field == "Theology") & (t.level == lev)].iloc[0]; b = t[(t.field == "Social work") & (t.level == lev)].iloc[0]
    for k in ["narrow", "broad"]:
        gap = b[f"in_field_{k}"] - a[f"in_field_{k}"]; se = np.hypot(a[f"se_{k}"], b[f"se_{k}"])
        print(f"{lev}, {k}: social work minus theology = {gap:.3f} (se {se:.3f}, z = {gap / se:.1f})")
