"""
package_beta.py
Run after the beta ablation finishes. No training: it reads outputs only.
  1. splits each beta's last-seed MARL test reward into return / ESG / crowding
  2. copies ablation_beta CSVs + figures into paper_package_v5
  3. writes the beta tables into paper_package_v5/RESULTS.md and re-zips the package

Usage:  python src/package_beta.py            (fails if ablation_beta.csv is missing)
"""
import os
import shutil
import subprocess
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "outputs_v5")
FIG = os.path.join(BASE, "figures_v5_lncs")
PKG = os.path.join(BASE, "paper_package_v5")
sys.path.insert(0, os.path.join(BASE, "src"))
from config import BETAS  # noqa: E402

summary_csv = os.path.join(OUT, "ablation_beta.csv")
if not os.path.exists(summary_csv):
    sys.exit(f"[package_beta] {summary_csv} not found: beta ablation did not finish.")

# 1. reward split per beta (last seed only: that is all ablation_beta.py saves)
split_rows = []
for b in BETAS:
    prefix = f"reward_split_beta{b:.2f}"
    subprocess.run([sys.executable, os.path.join(BASE, "src", "reward_decomposition.py"),
                    "--out_dir", OUT, "--beta", str(b), "--seeds", "0",
                    "--marl_glob", "beta_eval_{t}_b{b:.2f}.csv", "--single_glob", "",
                    "--prefix", prefix], check=True)
    tot = pd.read_csv(os.path.join(OUT, f"{prefix}_marl.csv"), index_col=0).loc["TOTAL"]
    split_rows.append({"beta": b, **tot.to_dict()})
split = pd.DataFrame(split_rows)
split.to_csv(os.path.join(OUT, "reward_split_beta_all.csv"), index=False)

# 2. copy files
os.makedirs(os.path.join(PKG, "data"), exist_ok=True)
os.makedirs(os.path.join(PKG, "figures"), exist_ok=True)
for f in os.listdir(OUT):
    if f.startswith("ablation_beta") and f.endswith(".csv") or f.startswith("reward_split_beta"):
        shutil.copy(os.path.join(OUT, f), os.path.join(PKG, "data", f))
for f in ("ablation_beta_bar.png", "ablation_beta_reward.png"):
    if os.path.exists(os.path.join(FIG, f)):
        shutil.copy(os.path.join(FIG, f), os.path.join(PKG, "figures", f))

# 3. tables into RESULTS.md
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


summary = pd.read_csv(summary_csv)
md = ["## β ablation (MARL, 2024 test set)", "",
      "### Table 7. Summary per β (from ablation_beta.csv)", "",
      md_table(summary.round(4)), "",
      "### Table 8. Portfolio reward split per β (sum of 9 tickers, last seed only)", "",
      md_table(split.round(3).rename(columns={"return": "Return", "esg_penalty": "ESG penalty",
                                     "crowding_penalty": "Crowding penalty",
                                     "total_reward": "Total reward",
                                     "invest_days": "Invest days"})), "",
      "Per-ticker splits: `data/reward_split_beta<β>_marl.csv`. Figures: "
      "`ablation_beta_bar.png`, `ablation_beta_reward.png`.", ""]
res = os.path.join(PKG, "RESULTS.md")
text = open(res, encoding="utf-8").read()
cut = text.find("## β ablation")
text = (text[:cut] if cut >= 0 else text + "\n") + "\n".join(md)
open(res, "w", encoding="utf-8").write(text)

# re-zip
zip_base = os.path.join(BASE, "paper_package_v5")
shutil.make_archive(zip_base, "zip", PKG)
print(f"[package_beta] done -> {zip_base}.zip")
