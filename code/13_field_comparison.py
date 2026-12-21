"""Step 13. Religion and social work programs compared on Scorecard outcomes (Section 5.2, Tables 2 and 8).

Programs are a four-digit approximation of the rule's six-digit program (common.programs): institution (six-digit OPEID), four-digit CIP code and credential
level, Puerto Rico excluded and multi-campus records that repeat a program combined. Fields: theology and religious
vocations (CIP 39), religious studies (CIP 38.02) and social work (CIP 44.07), bachelor's (CREDLEV 3) and master's
(CREDLEV 5). Outcomes are the published program medians: earnings one and four years after completion, median federal
debt at graduation (DEBT_ALL_STGP_EVAL_MDN) and the share of the four-year cohort with no reported earnings,
NWNE / (NWNE + WNE). Nothing here uses the rule's thresholds.

Three outputs. (1) Group medians by field, level and control. (2) Within-institution pairs: institutions that report
the outcome for both a religion program and a social work program at the same level; where an institution has several
programs in a field their medians are averaged, and the paired differences are tested with a Wilcoxon signed-rank test.
(3) The earnings comparison with the housing-allowance request refused and granted: theology earnings scaled by the
field-level upward shifts of step 2 (allowance 15 or 50 percent of salary, one-third of ministers opted out of Social
Security), with the failing counts of Table B2 alongside.
"""
import numpy as np
import pandas as pd
from scipy import stats
import config as C
from common import programs, save

f = programs()
f["cip4"] = f.CIPCODE.astype(str).str.zfill(4)
f["CREDLEV"] = pd.to_numeric(f.CREDLEV, errors="coerce")
f = f.rename(columns={"opeid6": "inst"})
NUM = ["EARN_MDN_4YR", "EARN_MDN_1YR", "EARN_COUNT_WNE_4YR", "EARN_COUNT_NWNE_4YR", "DEBT_ALL_STGP_EVAL_MDN"]
for c in NUM:
    f[c] = pd.to_numeric(f[c], errors="coerce")
THEO, RELS, SW = "Theology/ministry (39)", "Religious studies (38.02)", "Social work (44.07)"
f["field"] = np.select([f.cip4.str.startswith("39"), f.cip4 == "3802", f.cip4 == "4407"], [THEO, RELS, SW], default="")
d = f[(f.field != "") & f.CREDLEV.isin([3, 5])].copy()
d["level"] = d.CREDLEV.map({3: "Bachelor's", 5: "Master's"})
d["no_earnings_4yr"] = d.EARN_COUNT_NWNE_4YR / (d.EARN_COUNT_NWNE_4YR + d.EARN_COUNT_WNE_4YR)
d["debt_to_earnings"] = d.DEBT_ALL_STGP_EVAL_MDN / d.EARN_MDN_4YR

rows = []
for (lev, fld, ctl), g in d.groupby(["level", "field", "CONTROL"]):
    e = g[g.EARN_MDN_4YR.notna()]
    nw, w = g.EARN_COUNT_NWNE_4YR.sum(), g.EARN_COUNT_WNE_4YR.sum()
    rows.append(dict(level=lev, field=fld, control=ctl, programs=len(g), programs_with_earnings=len(e),
                     earners=int(e.EARN_COUNT_WNE_4YR.sum()), median_earn_4yr=e.EARN_MDN_4YR.median(),
                     median_earn_1yr=g.EARN_MDN_1YR.median(), median_debt=g.DEBT_ALL_STGP_EVAL_MDN.median(),
                     programs_with_debt=int(g.DEBT_ALL_STGP_EVAL_MDN.notna().sum()),
                     median_debt_to_earnings=g.debt_to_earnings.median(),
                     no_earnings_share_4yr=nw / (nw + w) if nw + w > 0 else np.nan))
groups = pd.DataFrame(rows)
print("== Group medians ==")
print(groups[groups.control.isin(["Public", "Private, nonprofit"])].round(3).to_string(index=False))
save(groups, "field_comparison_groups.csv")

out = []
for lev in ["Bachelor's", "Master's"]:
    for rel in [THEO, RELS]:
        a, b = d[(d.level == lev) & (d.field == rel)], d[(d.level == lev) & (d.field == SW)]
        for col in ["EARN_MDN_4YR", "EARN_MDN_1YR", "DEBT_ALL_STGP_EVAL_MDN", "no_earnings_4yr"]:
            A = a.dropna(subset=[col]).groupby("inst")[col].mean()
            B = b.dropna(subset=[col]).groupby("inst")[col].mean()
            j = pd.concat([A, B], axis=1, keys=["religion", "social_work"]).dropna()
            r = dict(level=lev, religion_field=rel, outcome=col, pairs=len(j))
            if len(j) >= 5:
                diff = j.religion - j.social_work
                r.update(religion_median=j.religion.median(), social_work_median=j.social_work.median(),
                         median_difference=diff.median(), share_religion_lower=float((diff < 0).mean()),
                         wilcoxon_p=float(stats.wilcoxon(diff).pvalue) if (diff != 0).any() else np.nan)
            out.append(r)
within = pd.DataFrame(out)
print("== Within-institution pairs (religion minus social work) ==")
print(within.round(3).to_string(index=False))
save(within, "field_comparison_within.csv")

t = d[(d.field == THEO) & (d.level == "Bachelor's") & (d.CONTROL == "Private, nonprofit")]
print(f"private nonprofit theology bachelor's programs: {len(t)}; with published four-year earnings: {int(t.EARN_MDN_4YR.notna().sum())}")
both = lambda a, b: len(set(a.inst) & set(b.inst))
th_, sw_ = d[d.field == THEO], d[d.field == SW]
print(f"institutions offering theology and social work (bachelor's or master's): {both(th_, sw_)}; both at the bachelor's level: "
      f"{both(th_[th_.CREDLEV == 3], sw_[sw_.CREDLEV == 3])}; both at the master's level: {both(th_[th_.CREDLEV == 5], sw_[sw_.CREDLEV == 5])}")

# (3) Housing-allowance request refused and granted
h = pd.read_csv(C.ACS / "h7_bounds_acs_shifts.csv"); h = h[h.opt > 0.3]
up = lambda g, s: float(h[(h.group == g) & (h.s == s)].up_pct.iloc[0])
t2 = pd.read_csv(C.TAB / "tableB2_earnings_constructions.csv") if (C.TAB / "tableB2_earnings_constructions.csv").exists() \
    else pd.read_csv(C.TAB / "table2_earnings_constructions.csv")
SC = [("Refused (published earnings)", 0, None), ("Granted, allowance 15% of salary", 1, 0.15), ("Granted, allowance 50% of salary", 2, 0.50)]
rows = []
for lev, grp in [("Bachelor's", "BA field 49 (theology)"), ("Master's", "Grad, BA field 49")]:
    L = d[d.level == lev]
    th = L[(L.field == THEO) & (L.CONTROL == "Private, nonprofit")]; swp = L[(L.field == SW) & (L.CONTROL == "Public")]
    swm = swp.EARN_MDN_4YR.median()
    A = L[L.field == THEO].dropna(subset=["EARN_MDN_4YR"]).groupby("inst").EARN_MDN_4YR.mean()
    B = L[L.field == SW].dropna(subset=["EARN_MDN_4YR"]).groupby("inst").EARN_MDN_4YR.mean()
    j = pd.concat([A, B], axis=1, keys=["t", "s"]).dropna()
    for lab, row, s_ in SC:
        sh = 0.0 if s_ is None else up(grp, s_)
        tm = th.EARN_MDN_4YR.median() * (1 + sh); diff = j.t * (1 + sh) - j.s
        rows.append(dict(level=lev, scenario=lab, shift_pct=round(100 * sh, 1), theology_median=round(tm),
                         public_social_work_median=swm, gap=round(tm - swm), gap_pct=round(100 * (tm / swm - 1), 1),
                         pairs=len(j), within_median_difference=round(diff.median()),
                         share_theology_lower=round(float((diff < 0).mean()), 3), wilcoxon_p=round(float(stats.wilcoxon(diff).pvalue), 3),
                         ba_fail=t2.ba_fail.iloc[row], grad_fail_national=t2.grad_fail_national.iloc[row],
                         pct_grad_earners_national=t2.pct_earners_national.iloc[row]))
hr = pd.DataFrame(rows)
print("== Housing-allowance request refused and granted ==")
print(hr.to_string(index=False))
save(hr, "housing_request_comparison.csv")
