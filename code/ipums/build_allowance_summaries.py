"""Turn phase3_allowance.json (written by phase3_allowance.py from the IPUMS extract) into the two committed summaries:
  data/acs/acs_allowance_grid.csv     every allowance, opt-out share, minister definition and clergy share
  data/acs/h7_bounds_acs_shifts.csv   the rows steps 4, 5 and 13 read (clergy and other religious workers, observed share)
The opt-out share is applied as a mixture: that share of ministers keeps its earnings and the rest have the allowance added or
removed in full. Columns up_att and dn_att keep the earlier treatment, which scaled every minister by allowance x (1 - opt-out).
Usage: python code/ipums/build_allowance_summaries.py   (from the repository root)"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = pd.DataFrame(json.load(open(ROOT / "data" / "raw" / "ipums" / "phase3_allowance.json"))["allowance"])
D = D[D.minister != "clergy and other religious workers"].copy()          # identical to the definition used in earlier steps
D["minister"] = D.minister.replace({"clergy and other religious workers (as in earlier steps)": "clergy and other religious workers"})
D.to_csv(ROOT / "data" / "acs" / "acs_allowance_grid.csv", index=False)
o = D[(D.minister == "clergy and other religious workers") & np.isclose(D.share_used, D.share_actual) & D.allowance.isin([0.15, 0.5])
      & (np.isclose(D.opt_out, 0) | np.isclose(D.opt_out, 0.3333))]
h = pd.DataFrame(dict(group=o.group, n=o.n, clergy_share=o.share_actual.round(3), base=o.base_median, s=o.allowance,
                      opt=o.opt_out.round(2), x=o.allowance, up_pct=o.up_mix.round(4), dn_pct=o.dn_mix.round(4)))
h.to_csv(ROOT / "data" / "acs" / "h7_bounds_acs_shifts.csv", index=False)
print(h.to_string(index=False))
