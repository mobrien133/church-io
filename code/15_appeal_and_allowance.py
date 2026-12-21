"""Step 15. The appeal on its own terms, design-based placement errors and the allowance grid (Tables 7 and 9; Sections 5.1, 7.2, 7.3).

Inputs are four summaries of the IPUMS USA extract, committed in data/acs/ because the microdata cannot be redistributed:
  acs_occ_credential.csv      median earnings by occupation and credential, employed adults aged 25-34 not enrolled, any degree field
  acs_credential_premium.csv  differences in log earnings by credential within occupation, age and hours held fixed
  acs_placement_design.csv    field-placement shares and gaps with standard errors from the survey's strata and clusters
  acs_allowance_grid.csv      shifts in group medians when the housing allowance is added or stripped, by allowance, share of
                              clergy opted out of Social Security, and (graduate group) clergy share after reweighting
code/ipums/phase2_extract.py produces them from the extract as one file, phase2_results.json. If that file is present at
data/raw/ipums/phase2_results.json this step rebuilds the four summaries from it; otherwise it reads the committed copies.

Outputs (output/tables/):
  table7_credential_premium.csv   Table 7
  field_placement_design.csv      standard errors quoted in Section 5.1
  housing_opt_out.csv             failing programs with the allowance added or stripped, by allowance and opt-out share (Section 7.3)
  table9_allowance_stress.csv     Table 9: graduate failures when the allowance is stripped, by clergy share and allowance
"""
import json
import numpy as np
import pandas as pd
import config as C
from common import save

src = C.RAW / "ipums" / "phase2_results.json"
if src.exists():
    J = json.load(open(src))
    a = pd.DataFrame(J["occ_credential"])
    a = a[(a.ages == "25-34") & (a.degree_field == "any field")].drop(columns=["ages", "degree_field"])
    a.to_csv(C.ACS / "acs_occ_credential.csv", index=False)
    pd.DataFrame(J["premium_reg"]).to_csv(C.ACS / "acs_credential_premium.csv", index=False)
    pd.DataFrame(J["placement"]).to_csv(C.ACS / "acs_placement_design.csv", index=False)
    pd.DataFrame(J["allowance"]).to_csv(C.ACS / "acs_allowance_grid.csv", index=False)
    print("Rebuilt the four ACS summaries from", src.name)
A = pd.read_csv(C.ACS / "acs_occ_credential.csv")
B = pd.read_csv(C.ACS / "acs_credential_premium.csv")
P = pd.read_csv(C.ACS / "acs_placement_design.csv")
D = pd.read_csv(C.ACS / "acs_allowance_grid.csv")

# Table 7
OCC = ["clergy (2040)", "religious workers (2040, 2050, 2060)", "social workers (2011-2014)", "social work, broad (2001-2016, 2025)"]
HS, BA_, GR = "1 high school", "4 bachelor's", "5 graduate"
rows = []
for o in OCC:
    r = dict(occupation=o)
    for h in ["all hours", "35+ hours"]:
        for lab, c in [("hs", HS), ("ba", BA_), ("grad", GR)]:
            x = A[(A.occupation == o) & (A.hours == h) & (A.credential == c)].iloc[0]
            k = "" if h == "all hours" else "_fulltime"
            r[f"median_{lab}{k}"] = x.median_earn; r[f"n_{lab}{k}"] = int(x.n)
    b = B[(B.ages == "25-34") & (B.occupation == o)]
    x = b[(b.credential == BA_) & (b.reference == "high school")].iloc[0]
    y = b[(b.credential == GR) & (b.reference == "bachelor's")].iloc[0]
    r.update(ba_over_hs_log=round(x.log_premium, 3), ba_over_hs_se=round(x.se, 3), ba_over_hs_pct=round(x.pct_premium, 1),
             grad_over_ba_log=round(y.log_premium, 3), grad_over_ba_se=round(y.se, 3), grad_over_ba_pct=round(y.pct_premium, 1))
    rows.append(r)
t7 = pd.DataFrame(rows); save(t7, "table7_credential_premium.csv")
print(t7[["occupation", "median_hs", "n_hs", "median_ba", "n_ba", "median_grad", "n_grad", "ba_over_hs_log", "ba_over_hs_se",
          "ba_over_hs_pct", "grad_over_ba_log", "grad_over_ba_se", "grad_over_ba_pct"]].to_string(index=False))

# Placement with design-based standard errors
save(P.round(4), "field_placement_design.csv")
g = P[P.group.str.startswith("gap")]
print(g[["level", "definition", "share", "se_srs", "se_design", "design_effect", "z_design"]].round(4).to_string(index=False))

# Failing programs under each allowance and opt-out share
ba = pd.read_csv(C.DER / "religion_ba_scored.csv", dtype={"CIPCODE": str})
gr = pd.read_csv(C.DER / "grad_programs_scored.csv")
is39 = ba.CIPCODE.str.zfill(4).str.startswith("39")
T, PH, G = "BA field 49 (theology)", "BA field 48 (phil/relig)", "Grad, BA field 49"
D["opt"] = D.opt_out.round(3)
obs = D[np.isclose(D.clergy_share_used, D.clergy_share_actual)]


def gfail(s):
    e = gr.earn4 * (1 + s)
    return int((e < gr.comp_national).sum()), int((e < gr.comp_instate).sum())


rows = []
for (s, o), t in obs[obs.group == T].groupby(["allowance", "opt"]):
    t = t.iloc[0]; p = obs[(obs.group == PH) & (obs.allowance == s) & (obs.opt == o)].iloc[0]
    q = obs[(obs.group == G) & (obs.allowance == s) & (obs.opt == o)].iloc[0]
    r = dict(allowance=s, opt_out=o)
    for lab, col in [("added", "up_pct"), ("stripped", "dn_pct"), ("stripped_w2_base", "w2_base_netted_to_w2")]:
        e = ba.earn4 * (1 + np.where(is39, t[col], p[col]))
        r[f"ba_shift_{lab}"] = round(100 * t[col], 1); r[f"ba_fail_{lab}"] = int((e < ba.th_rule).sum())
        n, i = gfail(q[col])
        r[f"grad_shift_{lab}"] = round(100 * q[col], 1); r[f"grad_fail_{lab}"] = n; r[f"grad_fail_instate_{lab}"] = i
    rows.append(r)
ho = pd.DataFrame(rows); save(ho, "housing_opt_out.csv"); print(ho.to_string(index=False))

# Table 9
rows = []
for _, q in D[D.group == G].iterrows():
    n, i = gfail(q.dn_pct); n2, i2 = gfail(q.w2_base_netted_to_w2)
    rows.append(dict(clergy_share=round(q.clergy_share_used, 2), observed_share=bool(np.isclose(q.clergy_share_used, q.clergy_share_actual)),
                     allowance=q.allowance, opt_out=q.opt, shift_pct=round(100 * q.dn_pct, 1), grad_fail_national=n, grad_fail_instate=i,
                     shift_pct_w2_base=round(100 * q.w2_base_netted_to_w2, 1), grad_fail_national_w2_base=n2, grad_fail_instate_w2_base=i2))
t9 = pd.DataFrame(rows); save(t9, "table9_allowance_stress.csv")
m = t9[np.isclose(t9.opt_out, 0.333) & t9.clergy_share.isin([0.29, 0.5, 0.7, 0.9])]
print("Table 9 (one-third opted out): shift in percent, then failing programs against the national comparator")
print(m.pivot(index="clergy_share", columns="allowance", values="shift_pct").to_string())
print(m.pivot(index="clergy_share", columns="allowance", values="grad_fail_national").to_string())
m2 = t9[np.isclose(t9.opt_out, 0.2)]
print("one-fifth opted out: failures from", m2.grad_fail_national.min(), "to", m2.grad_fail_national.max())
