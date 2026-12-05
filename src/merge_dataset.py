"""Prepare every data file the notebooks need from the two raw OpenML ARFF files.

Usage (from the repository root):
    python src/merge_dataset.py data/freMTPL2freq.arff data/freMTPL2sev.arff data

Outputs (written to the output folder, `data/` by default):
  freMTPL2freq.csv           : the frequency file as CSV            (notebooks 03, 04, archive)
  freMTPL2sev.csv            : the severity file as CSV             (notebooks 03, archive)
  fremtpl2_policy_level.csv  : 1 row / policy, features + ClaimNb + total ClaimAmount   (notebooks 01, 02)
  fremtpl2_claim_level.csv   : 1 row / claim, ClaimAmount + policy features            (severity models)
"""
import sys
from pathlib import Path

import pandas as pd


def read_arff(path):
    """Minimal ARFF reader (scipy can't read STRING attributes)."""
    cols, types = [], {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            s = line.strip()
            low = s.lower()
            if low.startswith("@attribute"):
                _, name, typ = s.split(None, 2)
                name = name.strip("'\"")
                cols.append(name)
                types[name] = typ.lower()
            elif low.startswith("@data"):
                skip = i
                break
    df = pd.read_csv(path, skiprows=skip, header=None, names=cols,
                     quotechar="'", comment="%", skipinitialspace=True)
    for c, t in types.items():
        if t == "string":
            df[c] = df[c].astype(str).str.strip("'\"")
    return df


def main(freq_path="data/freMTPL2freq.arff", sev_path="data/freMTPL2sev.arff", out_dir="data"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    freq = read_arff(freq_path)
    sev = read_arff(sev_path)
    freq["IDpol"] = freq["IDpol"].astype("int64")
    sev["IDpol"] = sev["IDpol"].astype("int64")

    print(f"freq: {freq.shape}, unique IDpol={freq.IDpol.nunique()}")
    print(f"sev : {sev.shape}, unique IDpol={sev.IDpol.nunique()}")

    # --- 0) Raw files as CSV (used directly by notebooks 03 and 04) ---
    freq.to_csv(out / "freMTPL2freq.csv", index=False)
    sev.to_csv(out / "freMTPL2sev.csv", index=False)

    # --- 1) Policy level: aggregate claims per policy, then left join ---
    agg = (sev.groupby("IDpol")
              .agg(ClaimAmount=("ClaimAmount", "sum"),
                   ClaimNb_sev=("ClaimAmount", "size"))
              .reset_index())
    policy = freq.merge(agg, on="IDpol", how="left", validate="one_to_one")
    policy[["ClaimAmount", "ClaimNb_sev"]] = policy[["ClaimAmount", "ClaimNb_sev"]].fillna(0)
    policy["ClaimNb_sev"] = policy["ClaimNb_sev"].astype(int)
    # Pure premium target (cost per year of exposure)
    policy["PurePremium"] = policy["ClaimAmount"] / policy["Exposure"]

    # --- 2) Claim level: each claim + its policy's features ---
    claim = sev.merge(freq, on="IDpol", how="inner", validate="many_to_one")

    # --- Data-quality report ---
    orphan = ~sev.IDpol.isin(freq.IDpol)
    no_amount = (policy.ClaimNb > 0) & (policy.ClaimNb_sev == 0)
    mismatch = policy.ClaimNb != policy.ClaimNb_sev
    print("\n--- Data quality checks ---")
    print(f"Claims in sev with no matching policy in freq: {orphan.sum()} rows "
          f"({sev.loc[orphan, 'IDpol'].nunique()} IDpol) -> dropped from claim-level")
    print(f"Policies with ClaimNb>0 but no amount in sev: {no_amount.sum()}")
    print(f"Policies where ClaimNb (freq) != number of claims in sev: {mismatch.sum()}")
    print(f"Policies with a claim amount > 0: {(policy.ClaimAmount > 0).sum()} "
          f"/ {len(policy)} ({(policy.ClaimAmount > 0).mean():.2%})")

    policy.to_csv(out / "fremtpl2_policy_level.csv", index=False)
    claim.to_csv(out / "fremtpl2_claim_level.csv", index=False)
    print(f"\npolicy-level: {policy.shape} -> fremtpl2_policy_level.csv")
    print(f"claim-level : {claim.shape} -> fremtpl2_claim_level.csv")
    return policy, claim


if __name__ == "__main__":
    main(*sys.argv[1:4])
