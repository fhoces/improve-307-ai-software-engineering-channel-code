"""From the firm records described in Section 3 of the paper to the 32.6 percent of equation (15).

Steps: the nine sample filters of Table A.2, the payroll share of software engineers in 2021, the AI beta of equation (13),
the cross-section regression of Table 1 column 4 (equation 14), the residualized AI-index return (footnote 19), and
equations (10) and (15). Our code, written from the paper; the authors published no code.
"""
import os
import sys
import numpy as np
import pandas as pd


class InputMissing(SystemExit):
    pass


def find(inputs, stem):
    for ext in (".csv", ".csv.gz"):
        p = os.path.join(inputs, stem + ext)
        if os.path.exists(p):
            return p
    raise InputMissing(f"STOP: input file missing: {stem}.csv (or .csv.gz) in the inputs folder")


def week_key(dates):
    iso = pd.to_datetime(dates).dt.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


# ---------------------------------------------------------------- reading
def read_french_weekly(path):
    """Kenneth French's weekly three-factor file: text lines, a header with Mkt-RF, then yyyymmdd rows in percent."""
    rows, started = [], False
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            parts = [x.strip() for x in line.strip().split(",")]
            if not started:
                if "Mkt-RF" in parts:
                    cols = parts[1:]
                    started = True
                continue
            if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
                if rows:
                    break
                continue
            rows.append([parts[0]] + [float(x) for x in parts[1:]])
    if not rows:
        raise InputMissing("STOP: no rows read from the French weekly factor file")
    ff = pd.DataFrame(rows, columns=["date"] + cols)
    ff["date"] = pd.to_datetime(ff["date"], format="%Y%m%d")
    for c in cols:
        ff[c] = ff[c] / 100.0
    return ff


def load(inputs, need_semis=True):
    d = {}
    d["ccm"] = pd.read_csv(find(inputs, "ccm_link"), dtype={"gvkey": str})
    d["company"] = pd.read_csv(find(inputs, "comp_company"), dtype={"gvkey": str, "naics": str, "sic": str})
    d["funda"] = pd.read_csv(find(inputs, "comp_funda"), dtype={"gvkey": str})
    d["crsp"] = pd.read_csv(find(inputs, "crsp_weekly"), parse_dates=["date"])
    d["ai"] = pd.read_csv(find(inputs, "thnq_weekly"), parse_dates=["date"])
    d["ff"] = read_french_weekly(find(inputs, "F-F_Research_Data_Factors_weekly"))
    d["pos"] = pd.read_csv(find(inputs, "revelio_positions"), parse_dates=["startdate", "enddate"])
    d["rmap"] = pd.read_csv(find(inputs, "revelio_company_map"), dtype={"gvkey": str})
    d["etf"] = pd.read_csv(find(inputs, "etf_holdings_2026-03"))
    if need_semis:
        d["semis"] = pd.read_csv(find(inputs, "semiconductor_classification"), dtype={"gvkey": str})
    return d


# ---------------------------------------------------------------- firm-level objects
def links(ccm, S):
    c = ccm[ccm["linktype"].isin(S["link_types"]) & ccm["linkprim"].isin(S["link_prims"])].copy()
    c["linkdt"] = pd.to_datetime(c["linkdt"])
    c["linkenddt"] = pd.to_datetime(c["linkenddt"]).fillna(pd.Timestamp("2099-12-31"))
    if S["link_active"] == "panel":
        a, b = pd.Timestamp(S["panel_start"]), pd.Timestamp(S["panel_end"])
        c = c[(c["linkdt"] <= b) & (c["linkenddt"] >= a)]
    else:
        t = pd.Timestamp("2021-12-31")
        c = c[(c["linkdt"] <= t) & (c["linkenddt"] >= t)]
    c["prim_rank"] = c["linkprim"].map({"P": 0, "C": 1})
    c = c.sort_values(["gvkey", "prim_rank", "linkdt"], ascending=[True, True, False])
    return c.drop_duplicates("gvkey")[["gvkey", "lpermno"]].rename(columns={"lpermno": "permno"})


def revelio_firm(pos, rmap, S):
    """Payroll share of software engineers and total employment, per gvkey, from positions held in 2021."""
    y0, y1 = pd.Timestamp(f"{S['revelio_year']}-01-01"), pd.Timestamp(f"{S['revelio_year']}-12-31")
    p = pos.copy()
    end = p["enddate"].fillna(pd.Timestamp("2099-12-31"))
    if S["revelio_window"] == "overlap":
        p = p[(p["startdate"] <= y1) & (end >= y0)]
        p["frac"] = 1.0
    elif S["revelio_window"] == "prorated":
        lo = p["startdate"].clip(lower=y0)
        hi = end.clip(upper=y1)
        p["frac"] = ((hi - lo).dt.days + 1).clip(lower=0) / ((y1 - y0).days + 1)
        p = p[p["frac"] > 0]
    else:
        p = p[(p["startdate"] <= y1) & (end >= y1)]
        p["frac"] = 1.0
    p = p.merge(rmap[["rcid", "gvkey"]], on="rcid", how="inner")
    p["pay"] = p["weight"] * p["salary"] * p["frac"]
    p["emp"] = p["weight"]
    p["is_swe"] = (p["job_category"] == S["swe_label"]).astype(float)
    p["pay_swe"] = p["pay"] * p["is_swe"]
    g = p.groupby("gvkey").agg(pay=("pay", "sum"), pay_swe=("pay_swe", "sum"), emp=("emp", "sum"))
    g = g[g["emp"] > 0]
    g["gamma_j"] = g["pay_swe"] / g["pay"]
    return g.reset_index()


def compustat_firm(company, funda, S):
    f = funda.copy()
    if S["comp_screen"]:
        f = f[(f["indfmt"] == "INDL") & (f["datafmt"] == "STD") & (f["popsrc"] == "D") & (f["consol"] == "C")]
    f = f.drop_duplicates(["gvkey", "fyear"])
    w = f[(f["fyear"] >= S["avg_first_year"]) & (f["fyear"] <= S["avg_last_year"])]
    avg = w.groupby("gvkey").agg(avg_at=("at", "mean"), avg_sale=("sale", "mean"))  # mean skips missing years
    s21 = f[f["fyear"] == S["gamma_sales_year"]].set_index("gvkey")["sale"].rename("sale21")
    out = company.set_index("gvkey").join(avg, how="left").join(s21, how="left").reset_index()
    out["sic_num"] = pd.to_numeric(out["sic"], errors="coerce")
    out["naics2"] = out["naics"].astype(str).str[:2]
    out["naics3"] = out["naics"].astype(str).str[:3]
    return out


def balanced_firms(crsp, ff, S):
    a, b = pd.Timestamp(S["panel_start"]), pd.Timestamp(S["panel_end"])
    weeks = ff[(ff["date"] >= a) & (ff["date"] <= b)].copy()
    weeks["wk"] = week_key(weeks["date"])
    need = set(weeks["wk"])
    c = crsp[(crsp["date"] >= a) & (crsp["date"] <= b)].copy()
    c["wk"] = week_key(c["date"])
    c = c[c["wk"].isin(need) & pd.to_numeric(c["ret"], errors="coerce").notna()]
    nweeks = c.groupby("permno")["wk"].nunique()
    full = set(nweeks[nweeks == len(need)].index)
    # market cap at the end of 2021: last week of 2021
    e = crsp[(crsp["date"] > pd.Timestamp("2021-12-24")) & (crsp["date"] <= pd.Timestamp("2021-12-31"))].copy()
    e["mcap"] = e["prc"].abs() * e["shrout"]
    has_cap = set(e.loc[e["mcap"].notna() & (e["mcap"] > 0), "permno"])
    return full & has_cap, weeks


# ---------------------------------------------------------------- sample (Table A.2)
def build_sample(d, S):
    lk = links(d["ccm"], S)
    comp = compustat_firm(d["company"], d["funda"], S)
    firms = lk.merge(comp, on="gvkey", how="inner")
    firms = firms[firms["permno"].isin(set(d["crsp"]["permno"]))]
    steps = [("Initial CRSP dataset (active GVKEY links)", firms)]

    sic = firms["sic_num"]
    keep = ~sic.between(S["sic_drop_low"], S["sic_drop_high"])
    firms = firms[keep]
    steps.append(("Drop SIC 6000-6999", firms))

    rev = revelio_firm(d["pos"], d["rmap"], S)
    firms = firms.merge(rev, on="gvkey", how="inner")
    steps.append(("Revelio match in 2021", firms))
    row3 = firms.copy()

    firms = firms[(firms["avg_at"] > 0) & (firms["avg_sale"] > 0)]
    steps.append(("Average sales/assets filter", firms))
    row4 = firms.copy()

    bal, weeks = balanced_firms(d["crsp"], d["ff"], S)
    firms = firms[firms["permno"].isin(bal)]
    steps.append(("Balanced panel", firms))

    tick = set(d["etf"]["ticker"].astype(str).str.upper().str.strip())
    firms = firms[~firms["tic"].astype(str).str.upper().str.strip().isin(tick)]
    steps.append(("Drop firms in THNQ/AIQ", firms))

    sem = d["semis"].drop_duplicates("gvkey").set_index("gvkey")["semiconductor_related"]
    missing = ~firms["gvkey"].isin(sem.index)
    if missing.any() and S["semis_missing"] == "error":
        raise SystemExit(f"STOP: {int(missing.sum())} firms reach the semiconductor step and are not in the classification file")
    flag = firms["gvkey"].map(sem).fillna(0).astype(int)
    firms = firms[flag != 1]
    steps.append(("Drop semiconductor-related firms", firms))

    firms = firms[~firms["naics2"].isin(S["naics2_drop"])]
    steps.append(("Drop NAICS 51/54", firms))

    if len(firms) < 2:
        raise SystemExit("STOP: fewer than two firms reach the Revelio size trim")
    cut = np.percentile(firms["emp"], S["size_trim_pct"], method=S["pctile_method"])
    firms = firms[firms["emp"] >= cut]
    steps.append(("Revelio size trim", firms))

    for name, f in steps:
        if len(f) == 0:
            raise SystemExit(f"STOP: no firm left after the step '{name}'")
    counts = pd.DataFrame([(name, len(f), int((f["sale21"] > 0).sum())) for name, f in steps],
                          columns=["filter", "firms", "firms_with_2021_sales"])
    return firms.reset_index(drop=True), counts, weeks, row3, row4


# ---------------------------------------------------------------- estimation
def ai_excess(d, weeks):
    ai = d["ai"].copy()
    ai["wk"] = week_key(ai["date"])
    w = weeks.merge(ai[["wk", "ret"]].rename(columns={"ret": "ai_ret"}), on="wk", how="left")
    if w["ai_ret"].isna().any():
        raise SystemExit("STOP: the AI index return is missing in some weeks of the panel")
    w["ai_ex"] = w["ai_ret"] - w["RF"]
    return w.sort_values("wk").reset_index(drop=True)


def first_stage(d, firms, w):
    """Equation (13): firm by firm, weekly excess return on the AI-index excess return and the FF3 factors."""
    c = d["crsp"][d["crsp"]["permno"].isin(set(firms["permno"]))].copy()
    c["wk"] = week_key(c["date"])
    c = c[c["wk"].isin(set(w["wk"]))]
    Y = c.pivot_table(index="wk", columns="permno", values="ret", aggfunc="first").reindex(w["wk"].values)
    if Y.isna().any().any():
        raise SystemExit("STOP: missing returns in the balanced panel")
    Y = Y.values - w["RF"].values[:, None]
    X = np.column_stack([np.ones(len(w)), w["ai_ex"], w["Mkt-RF"], w["SMB"], w["HML"]])
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    permnos = c.pivot_table(index="wk", columns="permno", values="ret", aggfunc="first").columns
    return pd.Series(B[1], index=permnos, name="beta_ai")


def residual_ai(w, S):
    """Footnote 19: tilde R = a_hat + e_hat from the projection of the AI-index excess return on the factors."""
    X = np.column_stack([np.ones(len(w)), w["Mkt-RF"], w["SMB"], w["HML"]])
    b, *_ = np.linalg.lstsq(X, w["ai_ex"].values, rcond=None)
    e = w["ai_ex"].values - X @ b
    tilde = e + b[0] if S["resid_keep_intercept"] else e
    out = w[["date", "wk"]].copy()
    out["tilde"] = tilde
    if S["window_start"] == "chatgpt":
        start = pd.Timestamp("2022-11-30") - pd.Timedelta(days=pd.Timestamp("2022-11-30").weekday())
    else:
        start = pd.Timestamp(S["window_start"])
    win = out[(out["date"] >= start) & (out["date"] <= pd.Timestamp(S["window_end"]))]
    return float(win["tilde"].sum()), len(win), out


def drop_singletons(df, cols):
    while True:
        bad = np.zeros(len(df), dtype=bool)
        for c in cols:
            n = df.groupby(c)[c].transform("size").values
            bad |= n == 1
        if not bad.any():
            return df
        df = df[~bad]


def ols_hc1(y, X):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    n, k = X.shape[0], np.linalg.matrix_rank(X)
    meat = (X * (e ** 2)[:, None]).T @ X
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    return b, np.sqrt(np.diag(V)), n


def second_stage(firms, S):
    """Equation (14), Table 1 column 4."""
    f = firms.copy()
    if S["quintile_sample"] == "main":
        f["q_at"] = pd.qcut(f["avg_at"], 5, labels=False)
        f["q_sale"] = pd.qcut(f["avg_sale"], 5, labels=False)
    cut = np.percentile(f["gamma_j"], S["share_trim_pct"], method=S["pctile_method"])
    f = f[f["gamma_j"] <= cut].copy()
    n_after_trim = len(f)
    if S["quintile_sample"] == "regression":
        f["q_at"] = pd.qcut(f["avg_at"], 5, labels=False)
        f["q_sale"] = pd.qcut(f["avg_sale"], 5, labels=False)
    f["ind"] = f["naics"].astype(str).str[:S["industry_digits"]]
    if S["drop_singletons"]:
        f = drop_singletons(f, ["ind", "q_at", "q_sale"])
    D = pd.get_dummies(f[["ind", "q_at", "q_sale"]].astype(str), drop_first=True).astype(float)
    X = np.column_stack([np.ones(len(f)), f["gamma_j"].values, D.values])
    if len(f) <= X.shape[1]:
        raise SystemExit(f"STOP: {len(f)} firms left for the second stage, too few for its {X.shape[1]} regressors")
    b, se, n = ols_hc1(f["beta_ai"].values, X)
    return {"delta": float(b[1]), "se": float(se[1]), "n": int(n), "n_after_trim": n_after_trim,
            "share_p99": float(cut)}


def gamma_economy(row3, row4, S):
    """Section 3.4: sales-weighted mean and variance of the payroll share, all-sector sample."""
    g = row3 if S["gamma_sample"] == "row3" else row4
    g = g[g["sale21"] > 0]
    wt = g["sale21"] / g["sale21"].sum()
    gbar = float((wt * g["gamma_j"]).sum())
    var = float((wt * (g["gamma_j"] - gbar) ** 2).sum())
    return gbar, var, len(g)


def inversion(delta, gamma, var_gamma, cum, S):
    """Equations (10) and (15)."""
    eps, sig = S["epsilon"], S["sigma"]
    mu = eps / (eps - 1)
    alpha = S["alpha_printed"] if S["alpha_source"] == "printed" else mu * S["labor_to_gross_output"]
    Sigma = sig + (alpha * (eps - 1) - (sig - 1)) * var_gamma / (gamma * (1 - gamma))
    delta_S = alpha * (eps - 1) / Sigma
    kappa = delta / delta_S
    return {"alpha": alpha, "Sigma": Sigma, "delta_S": delta_S, "kappa": kappa, "gain": kappa * cum,
            "gdp_by_product": gamma * kappa * cum}


def run(inputs, S):
    d = load(inputs)
    firms, counts, weeks, row3, row4 = build_sample(d, S)
    w = ai_excess(d, weeks)
    betas = first_stage(d, firms, w)
    firms = firms.merge(betas.rename_axis("permno").reset_index(), on="permno", how="left")
    reg = second_stage(firms, S)
    cum, nwin, tilde = residual_ai(w, S)
    gbar, var, ng = gamma_economy(row3, row4, S)
    inv = inversion(reg["delta"], gbar, var, cum, S)
    res = dict(reg)
    res.update({"n_weeks_panel": len(w), "cum_resid_ai": cum, "n_weeks_window": nwin,
                "gamma_bar": gbar, "var_gamma": var, "n_gamma_sample": ng})
    res.update(inv)
    return res, counts, firms, tilde
