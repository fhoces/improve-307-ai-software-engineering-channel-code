"""Seeded generator of MADE-UP files that look like the private inputs of the paper (CRSP, Compustat, CCM links,
Revelio Labs positions) and the public ones (French weekly factors, an AI ETF return, ETF holdings).

  python3 code/make_fake.py <out folder> [seed]

Every number here is invented. The truth of the generator (its own slope, payroll shares, fates of firms, cumulative
abnormal AI return) goes to <out>/truth/ for the tests. No value printed in the paper is used.
"""
import json
import os
import string
import sys

import numpy as np
import pandas as pd

N_FIRMS = 5000               # firms with an active link
# Shares of firms that leave at each filter: the second check's own round values (29 December 2026), chosen without
# reference to the paper (the first version copied the drop rates of Table A.2, rounded).
FATE_P = [("financial", 0.10), ("no_revelio", 0.20), ("nonpos", 0.08), ("unbalanced", 0.15),
          ("etf", 0.05), ("semis", 0.04), ("naics5154", 0.22)]
DELTA_TRUE = 0.9             # the generator's own slope of the AI beta on the payroll share
A_AI = 0.0012                # weekly abnormal return of the AI index
PSI_AI = np.array([1.3, 0.2, -0.5])
CATS = ["Software Engineer", "Engineer", "Sales", "Marketing", "Finance", "Admin", "Operations", "Scientist",
        "Management", "Healthcare"]
OTHER_NAICS3 = ["311", "312", "322", "324", "325", "326", "327", "331", "332", "333", "334", "335", "336", "339",
                "423", "424", "441", "445", "448", "452", "454", "481", "484", "486", "211", "212", "213", "221",
                "236", "237", "238", "531", "532", "561", "562", "611", "621", "622", "623", "711", "713", "721",
                "722", "811", "492", "493", "483", "325", "334", "336", "333", "339"]


def fridays(a, b):
    return pd.date_range(a, b, freq="W-FRI")


def main(out, seed=307):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(out, "truth"), exist_ok=True)

    # ---- firms and fates
    n = N_FIRMS
    fate = np.array(["good"] * n, dtype=object)
    alive = np.ones(n, bool)
    for name, p in FATE_P:
        hit = alive & (rng.random(n) < p)
        fate[hit] = name
        alive &= ~hit
    r8 = np.where(alive)[0]
    n8 = len(r8)
    h = 0.05 * (n8 - 1)
    fl = int(np.floor(h))
    k_tiny = fl + 1 if h - fl > 1e-12 else fl
    fate[rng.choice(r8, k_tiny, replace=False)] = "tiny"

    gvkey = np.array([f"{x:06d}" for x in rng.choice(np.arange(1000, 400000), n, replace=False)])
    permno = rng.choice(np.arange(10000, 93000), n + 600, replace=False)
    letters = np.array(list(string.ascii_uppercase))
    tics = set()
    while len(tics) < n + 600:
        tics.add("".join(rng.choice(letters, rng.integers(2, 5))))
    tics = np.array(sorted(tics))
    rng.shuffle(tics)
    tic = tics[:n]

    naics3 = rng.choice(OTHER_NAICS3, n)
    sic = rng.integers(1000, 5999, n)
    naics3[fate == "financial"] = rng.choice(["522", "523", "524", "525"], (fate == "financial").sum())
    sic[fate == "financial"] = rng.integers(6000, 7000, (fate == "financial").sum())
    m = fate == "naics5154"
    naics3[m] = rng.choice(["511", "513", "518", "519", "541", "541"], m.sum())
    sic[m] = rng.choice([7372, 7370, 7373, 8711, 7374], m.sum())
    m = fate == "semis"
    naics3[m] = rng.choice(["334", "334", "334", "333", "513"], m.sum())
    sic[m] = 3674
    # two singleton industries among the kept firms
    good_idx = np.where(fate == "good")[0]
    naics3[good_idx[:2]] = ["115", "316"]
    naics6 = np.array([c + f"{rng.integers(0, 999):03d}" for c in naics3])
    company = pd.DataFrame({"gvkey": gvkey, "conm": [f"FIRM {g} INC" for g in gvkey], "tic": tic,
                            "sic": sic.astype(str), "naics": naics6,
                            "busdesc": [f"Company {g} makes and sells products in industry {c}." for g, c in
                                        zip(gvkey, naics6)]})
    # firms outside row 1: links ended in 2019, or link type NU
    nx = 400
    xg = np.array([f"{x:06d}" for x in rng.choice(np.arange(400001, 500000), nx, replace=False)])
    company = pd.concat([company, pd.DataFrame({"gvkey": xg, "conm": [f"OLD {g} CORP" for g in xg],
                                                "tic": tics[n:n + nx], "sic": "3500", "naics": "333111",
                                                "busdesc": "Old firm."})], ignore_index=True)

    # ---- CCM links
    ccm = pd.DataFrame({"gvkey": gvkey, "lpermno": permno[:n], "linktype": rng.choice(["LU", "LC"], n, p=[.8, .2]),
                        "linkprim": rng.choice(["P", "C"], n, p=[.9, .1]),
                        "linkdt": pd.to_datetime("1990-01-01") + pd.to_timedelta(rng.integers(0, 11000, n), "D"),
                        "linkenddt": pd.NaT})
    sec = rng.choice(n, 150, replace=False)  # secondary links pointing to other permnos: must not be used
    ccm_sec = pd.DataFrame({"gvkey": gvkey[sec], "lpermno": permno[n + 400:n + 550], "linktype": "LU",
                            "linkprim": "J", "linkdt": pd.Timestamp("2005-01-01"), "linkenddt": pd.NaT})
    old = pd.DataFrame({"gvkey": xg, "lpermno": permno[n:n + nx // 2].tolist() + permno[n:n + nx // 2].tolist(),
                        "linktype": ["LU"] * (nx // 2) + ["NU"] * (nx // 2), "linkprim": "P",
                        "linkdt": pd.Timestamp("2000-01-01"),
                        "linkenddt": [pd.Timestamp("2019-06-30")] * (nx // 2) + [pd.NaT] * (nx // 2)})
    old["lpermno"] = permno[n:n + nx]
    ccm = pd.concat([ccm, ccm_sec, old], ignore_index=True).sample(frac=1, random_state=seed)
    ccm["linkdt"] = ccm["linkdt"].dt.strftime("%Y-%m-%d")
    ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"]).dt.strftime("%Y-%m-%d")
    ccm.to_csv(os.path.join(out, "ccm_link.csv"), index=False)

    # ---- Compustat annual fundamentals, 2017-2021
    allg = np.concatenate([gvkey, xg])
    allf = np.concatenate([fate, np.array(["outside"] * nx, dtype=object)])
    size = np.exp(rng.normal(5.5, 2.0, len(allg)))
    rows = []
    for g, f, s in zip(allg, allf, size):
        for y in range(2017, 2022):
            at = s * np.exp(rng.normal(0, 0.1)) * 1.4
            sale = s * np.exp(rng.normal(0, 0.15))
            if f == "nonpos":
                at, sale = (np.nan, np.nan) if rng.random() < 0.5 else (at, 0.0)
            elif rng.random() < 0.08 and y != 2021:
                at, sale = np.nan, np.nan
            rows.append((g, y, f"{y}-12-31", "INDL", "STD", "D", "C", round(at, 3) if at == at else np.nan,
                         round(sale, 3) if sale == sale else np.nan))
            if rng.random() < 0.02:  # a duplicate in the financial-services format: the screen must drop it
                rows.append((g, y, f"{y}-12-31", "FS", "STD", "D", "C", 1e6, 1e6))
    funda = pd.DataFrame(rows, columns=["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol",
                                        "at", "sale"])
    # a few kept firms without a 2021 row: they leave the gamma sample but not the regression sample
    drop21 = rng.choice(good_idx, 40, replace=False)
    funda = funda[~(funda["gvkey"].isin(gvkey[drop21]) & (funda["fyear"] == 2021))]
    funda.to_csv(os.path.join(out, "comp_funda.csv"), index=False)
    company.to_csv(os.path.join(out, "comp_company.csv"), index=False)

    # ---- Revelio positions and company map
    rmap_rows, pos_rows = [], []
    rcids = rng.choice(np.arange(100000, 999999), n, replace=False)
    swe_p = np.where(rng.random(n) < 0.1, 0.0, rng.beta(0.7, 9, n))
    swe_p[(fate == "naics5154")] = rng.beta(3, 5, (fate == "naics5154").sum())
    uid = 0
    pid = 0
    wbase = {c: 1.3 for c in CATS}
    wbase.update({"Software Engineer": 0.7, "Management": 0.6, "Engineer": 0.9})
    sbase = {c: 70000.0 for c in CATS}
    sbase.update({"Software Engineer": 150000.0, "Management": 160000.0, "Engineer": 110000.0, "Scientist": 105000.0})
    other = CATS[1:]
    for i in range(n):
        f = fate[i]
        if f == "no_revelio" and rng.random() < 0.5:
            continue  # not in the Revelio company map at all
        rmap_rows.append((rcids[i], gvkey[i], f"FIRM {gvkey[i]}"))
        if f == "tiny":
            n21 = rng.integers(2, 7)
        elif f == "no_revelio":
            n21 = 0
        else:
            n21 = rng.integers(25, 90)
        nout = rng.integers(3, 15)
        for j in range(n21 + nout):
            in21 = j < n21
            cat = "Software Engineer" if rng.random() < swe_p[i] else other[rng.integers(0, len(other))]
            if in21:
                sd = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(rng.integers(0, 2556)))
                ed = pd.NaT if rng.random() < 0.6 else pd.Timestamp("2021-01-01") + pd.Timedelta(
                    days=int(rng.integers(0, 1500)))
            elif rng.random() < 0.5:
                sd = pd.Timestamp("2012-01-01") + pd.Timedelta(days=int(rng.integers(0, 1800)))
                ed = sd + pd.Timedelta(days=int(rng.integers(30, 365)))
                ed = min(ed, pd.Timestamp("2020-12-31"))
            else:
                sd = pd.Timestamp("2022-01-01") + pd.Timedelta(days=int(rng.integers(0, 1300)))
                ed = pd.NaT
            w = wbase[cat] * np.exp(rng.normal(0, 0.15))
            if f == "tiny":
                w = min(w, 1.5)
            else:
                w = max(w, 0.5)
            pos_rows.append((uid, pid, rcids[i], sd.strftime("%Y-%m-%d"),
                             "" if pd.isna(ed) else ed.strftime("%Y-%m-%d"), cat,
                             "15-1252.00" if cat == "Software Engineer" else "11-1021.00",
                             round(sbase[cat] * np.exp(rng.normal(0, 0.25)), 0), round(w, 4)))
            uid += 1
            pid += 1
    pos = pd.DataFrame(pos_rows, columns=["user_id", "position_id", "rcid", "startdate", "enddate", "job_category",
                                          "onet_code", "salary", "weight"])
    pos.to_csv(os.path.join(out, "revelio_positions.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(rmap_rows, columns=["rcid", "gvkey", "company"]).to_csv(
        os.path.join(out, "revelio_company_map.csv"), index=False)

    # truth: payroll share and employment from positions in 2021 (overlap rule)
    p = pos.copy()
    p["sd"] = pd.to_datetime(p["startdate"])
    p["ed"] = pd.to_datetime(p["enddate"]).fillna(pd.Timestamp("2099-01-01"))
    p = p[(p["sd"] <= "2021-12-31") & (p["ed"] >= "2021-01-01")]
    p["pay"] = p["salary"] * p["weight"]
    p["swe"] = p["pay"] * (p["job_category"] == "Software Engineer")
    gt = p.groupby("rcid").agg(pay=("pay", "sum"), swe=("swe", "sum"), emp=("weight", "sum"))
    rc2g = dict(zip(rcids, gvkey))
    gt.index = [rc2g[r] for r in gt.index]
    gamma_true = (gt["swe"] / gt["pay"]).rename("gamma_true")

    # ---- weekly factors (French format), AI index, firm returns
    wk_all = fridays("2021-01-08", "2025-12-26")
    good_fri = {"2022-04-15", "2023-04-07", "2024-03-29", "2025-04-18"}
    dates = pd.DatetimeIndex([d - pd.Timedelta(days=1) if d.strftime("%Y-%m-%d") in good_fri else d for d in wk_all])
    T = len(dates)
    F = np.column_stack([rng.normal(0.002, 0.022, T), rng.normal(0, 0.012, T), rng.normal(0, 0.015, T)])
    F = np.round(F * 100, 2) / 100
    RF = np.round(np.clip(rng.normal(0.0006, 0.0003, T), 0, None) * 100, 3) / 100
    e_ai = rng.normal(0, 0.025, T)
    ai_ex = A_AI + np.einsum('tk,k->t', F, PSI_AI) + e_ai  # einsum: no threaded BLAS, same digits each run
    with open(os.path.join(out, "F-F_Research_Data_Factors_weekly.csv"), "w") as fh:
        fh.write("This file was created by a made-up generator using no real data.\n")
        fh.write("The weekly returns are in percent.\n\n")
        fh.write(",Mkt-RF,SMB,HML,RF\n")
        for d, f, r in zip(dates, F, RF):
            fh.write(f"{d:%Y%m%d},{f[0]*100:8.2f},{f[1]*100:8.2f},{f[2]*100:8.2f},{r*100:8.3f}\n")
        fh.write("\nCopyright made-up\n")
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ret": np.round(ai_ex + RF, 6)}).to_csv(
        os.path.join(out, "thnq_weekly.csv"), index=False)

    # firm betas: the generator's own model
    ind_eff = {c: rng.normal(0, 0.3) for c in sorted(set(naics3))}
    gam = np.array([gamma_true.get(g, 0.0) for g in gvkey])
    gam_ind = pd.Series(gam).groupby(naics3).transform("mean").values
    logat = np.log(size[:n])
    beta = 0.5 + DELTA_TRUE * gam + np.array([ind_eff[c] for c in naics3]) + 0.6 * gam_ind \
        + 0.04 * (logat - 5.5) + rng.normal(0, 0.25, n)
    psi = rng.normal([0.9, 0.3, 0.1], 0.3, (n, 3))
    a = rng.normal(0, 0.001, n)
    start = np.searchsorted(dates, pd.Timestamp("2021-12-27"))
    dd = dates[start:]
    Tt = len(dd)
    R = a[:, None] + beta[:, None] * ai_ex[start:][None, :] + np.einsum('nk,tk->nt', psi, F[start:]) \
        + rng.normal(0, 0.045, (n, Tt)) \
        + RF[start:][None, :]
    prc = np.exp(rng.normal(3, 1, n))[:, None] * np.cumprod(1 + R, axis=1)
    shr = rng.integers(1000, 500000, n).astype(float)
    ret = np.round(R, 6).astype(object)
    prc_o = np.round(np.where(rng.random((n, Tt)) < 0.05, -prc, prc), 4).astype(object)
    for i in np.where(fate == "unbalanced")[0]:
        if rng.random() < 0.5:
            ret[i, rng.choice(np.arange(1, Tt), rng.integers(1, 20), replace=False)] = ""
        else:
            prc_o[i, 0] = ""
    df = pd.DataFrame({"permno": np.repeat(permno[:n], Tt), "date": np.tile(dd.strftime("%Y-%m-%d"), n),
                       "ret": ret.ravel(), "prc": prc_o.ravel(), "shrout": np.repeat(shr, Tt)})
    extra_p = np.concatenate([permno[n:n + nx], permno[n + 400:n + 550]])
    ext = pd.DataFrame({"permno": np.repeat(extra_p, Tt), "date": np.tile(dd.strftime("%Y-%m-%d"), len(extra_p)),
                        "ret": np.round(rng.normal(0, 0.05, len(extra_p) * Tt), 6), "prc": 10.0, "shrout": 1000.0})
    pd.concat([df, ext]).to_csv(os.path.join(out, "crsp_weekly.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})

    # ---- ETF holdings, March 2026
    et = list(tic[fate == "etf"]) + list(rng.choice(tic[fate == "financial"], 5)) + [f"F{x}" for x in range(60)]
    funds = rng.choice(["THNQ", "AIQ"], len(et))
    pd.DataFrame({"fund": funds, "ticker": et, "name": [f"HOLDING {t}" for t in et],
                  "weight": np.round(rng.uniform(0.2, 3.0, len(et)), 2)}).to_csv(
        os.path.join(out, "etf_holdings_2026-03.csv"), index=False)

    # ---- semiconductor classification (stands for the language model's answer)
    reach7 = np.isin(fate, ["semis", "naics5154", "tiny", "good"])
    sc = pd.DataFrame({"gvkey": gvkey[reach7], "tic": tic[reach7], "conm": company["conm"].values[:n][reach7],
                       "naics": naics6[reach7], "semiconductor_related": (fate[reach7] == "semis").astype(int)})
    sc["semiconductor_category"] = np.where(sc["semiconductor_related"] == 1, "chip_design", "none")
    sc["semiconductor_reason"] = "made-up"
    sc.to_csv(os.path.join(out, "semiconductor_classification.csv"), index=False)

    # ---- truth for the tests
    order = ["financial", "no_revelio", "nonpos", "unbalanced", "etf", "semis", "naics5154", "tiny"]
    counts = [n]
    for o in order:
        counts.append(counts[-1] - int((fate == o).sum()))
    row3 = [g for g, f in zip(gvkey, fate) if f not in ("financial", "no_revelio")]
    s21 = funda[(funda["fyear"] == 2021) & (funda["indfmt"] == "INDL")].set_index("gvkey")["sale"]
    g3 = pd.DataFrame({"gamma": gamma_true.reindex(row3), "sale": s21.reindex(row3)})
    g3 = g3[g3["sale"] > 0]
    wts = g3["sale"] / g3["sale"].sum()
    gbar = float((wts * g3["gamma"]).sum())
    var = float((wts * (g3["gamma"] - gbar) ** 2).sum())
    win = (dates >= pd.Timestamp("2022-11-01")) & (dates <= pd.Timestamp("2025-12-31"))
    truth = {"seed": seed, "delta_true": DELTA_TRUE, "counts": counts, "k_tiny": k_tiny,
             "gamma_bar_true": gbar, "var_gamma_true": var,
             "cum_true": float(A_AI * win.sum() + e_ai[win].sum()), "weeks_in_window": int(win.sum()),
             "a_ai_times_weeks": float(A_AI * win.sum())}
    with open(os.path.join(out, "truth", "truth.json"), "w") as fh:
        json.dump(truth, fh, indent=1)
    pd.DataFrame({"gvkey": gamma_true.index, "gamma_true": gamma_true.values, "emp_true": gt["emp"].values}).to_csv(
        os.path.join(out, "truth", "gamma_true.csv"), index=False)
    pd.DataFrame({"gvkey": gvkey, "fate": fate, "beta_true": beta}).to_csv(os.path.join(out, "truth", "fates.csv"), index=False)
    print(json.dumps(truth))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 307)
