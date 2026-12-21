"""Step 13. Religion and social work programs compared on Scorecard outcomes (comparison section of the paper).

Fields: theology and religious vocations (CIP 39), religious studies (CIP 38.02) and social work (CIP 44.07), bachelor's
(CREDLEV 3) and master's (CREDLEV 5). Outcomes are the published program medians: earnings one and four years after
completion, median federal debt at graduation (DEBT_ALL_STGP_EVAL_MDN) and the share of the four-year cohort with no
reported earnings, NWNE / (NWNE + WNE). Nothing here uses the rule's thresholds.

Two comparisons. (1) Group medians by field, level and control. (2) Within-institution pairs: colleges that report the
outcome for both a religion program and a social work program at the same level; where a college has several programs in
a field their medians are averaged, and the paired differences are tested with a Wilcoxon signed-rank test.
"""
import numpy as np
import pandas as pd
from scipy import stats
import config as C
from common import save

f = pd.read_csv(C.SCORECARD, low_memory=False)
f["cip4"] = f.CIPCODE.astype(str).str.zfill(4)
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
            A = a.dropna(subset=[col]).groupby("UNITID")[col].mean()
            B = b.dropna(subset=[col]).groupby("UNITID")[col].mean()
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
