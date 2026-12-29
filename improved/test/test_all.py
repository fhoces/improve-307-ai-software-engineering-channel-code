"""Tests of the build, on made-up files and on the paper's printed values.

  python3 test/test_all.py [--code <code folder>] [--fake <made-up folder>] [--paper <paper text file>] [--out <file>]

Without --fake, the made-up files are generated in a temporary folder by code/make_fake.py (seed 307).
Writes each check with its pair of numbers and PASS or FAIL; exits 1 when one fails.
The printed values of the paper appear only here, in T9, a comparison reported as MATCH or MISS that does not
decide the exit code (it is arithmetic on rounded printed inputs).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def match_rule(ours, printed, digits):
    """Within 4 percent in levels, same sign, AND rounds to the printed digits (both)."""
    band = abs(ours - printed) <= 0.04 * abs(printed) and np.sign(ours) == np.sign(printed)
    rounds = round(ours, digits) == round(printed, digits)
    return band and rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=os.path.join(ROOT, "code"))
    ap.add_argument("--fake", default=None)
    ap.add_argument("--paper", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "checks.txt"))
    ap.add_argument("--switch", action="append", default=[], help="switch=value passed to run_all.py")
    a = ap.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               NUMEXPR_MAX_THREADS="2", POLARS_MAX_THREADS="2")
    tmp = tempfile.mkdtemp()
    fake = a.fake
    if fake is None:
        fake = os.path.join(tmp, "fake")
        subprocess.run([sys.executable, os.path.join(a.code, "make_fake.py"), fake, "307"], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    out = os.path.join(tmp, "out")
    r = subprocess.run([sys.executable, os.path.join(a.code, "run_all.py"), fake, out] + a.switch, env=env,
                       capture_output=True, text=True)
    lines, ok = [], True

    def check(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        lines.append(f"{'PASS' if passed else 'FAIL'}\t{name}\t{detail}")

    check("T0 the chain runs", r.returncode == 0, (r.stderr or "")[-300:].replace("\n", " "))
    truth = json.load(open(os.path.join(fake, "truth", "truth.json")))
    if r.returncode == 0:
        res = json.load(open(os.path.join(out, "results.json")))
        counts = pd.read_csv(os.path.join(out, "counts.tsv"), sep="\t")
        firms = pd.read_csv(os.path.join(out, "firm_betas.csv"), dtype={"gvkey": str, "naics": str})
        fates = pd.read_csv(os.path.join(fake, "truth", "fates.csv"), dtype={"gvkey": str})
        gtrue = pd.read_csv(os.path.join(fake, "truth", "gamma_true.csv"), dtype={"gvkey": str})

        # T1 counts after each of the nine filters of Table A.2 against the generator's fates
        for i, (got, want) in enumerate(zip(counts["firms"], truth["counts"]), 1):
            check(f"T1.{i} firms after row {i} ({counts['filter'][i-1]})", got == want, f"ours {got} vs fates {want}")

        # T2 payroll share of every regression firm against the generator's own share
        m = firms.merge(gtrue, on="gvkey", how="left")
        dif = float(np.nanmax(np.abs(m["gamma_j"] - m["gamma_true"]))) if m["gamma_true"].notna().all() else np.inf
        check("T2 payroll shares gamma_j (max abs difference)", dif < 1e-9, f"{dif:.2e}")

        # T2b Revelio-weighted employment of every regression firm, the measure of the size trim (Table A.2 row 9),
        # against the generator's own; added by the second check (a head count in place of the weights passed T1).
        if "emp_true" in gtrue.columns:
            de = float(np.nanmax(np.abs(m["emp"] - m["emp_true"]))) if m["emp_true"].notna().all() else np.inf
            check("T2b Revelio-weighted employment (max abs difference)", de < 1e-6, f"{de:.2e}")
        else:
            check("T2b Revelio-weighted employment (max abs difference)", False, "emp_true missing from the generator")

        # T3 sales-weighted gamma and its variance (Section 3.4) against the generator
        check("T3a gamma (sales-weighted)", abs(res["gamma_bar"] - truth["gamma_bar_true"]) < 1e-9,
              f"ours {res['gamma_bar']:.6f} vs truth {truth['gamma_bar_true']:.6f}")
        check("T3b variance of gamma (sales-weighted)", abs(res["var_gamma"] - truth["var_gamma_true"]) < 1e-9,
              f"ours {res['var_gamma']:.6f} vs truth {truth['var_gamma_true']:.6f}")

        # T4 first-stage betas against the generator's betas
        mb = firms.merge(fates, on="gvkey")
        mad = float(np.mean(np.abs(mb["beta_ai"] - mb["beta_true"])))
        cor = float(np.corrcoef(mb["beta_ai"], mb["beta_true"])[0, 1])
        check("T4 first-stage AI betas vs generator (mean abs diff < 0.15, corr > 0.9)", mad < 0.15 and cor > 0.9,
              f"mad {mad:.3f}, corr {cor:.3f}")

        # T5 the slope delta recovers the generator's slope within 3 robust SE
        check("T5 delta vs generator slope (within 3 SE)", abs(res["delta"] - truth["delta_true"]) < 3 * res["se"],
              f"ours {res['delta']:.4f} (SE {res['se']:.4f}) vs {truth['delta_true']}")

        # T6 independent second stage (statsmodels, formula with dummies, HC1) on our firm file
        try:
            import statsmodels.formula.api as smf
            f = firms.copy()
            f["q_at"] = pd.qcut(f["avg_at"], 5, labels=False)
            f["q_sale"] = pd.qcut(f["avg_sale"], 5, labels=False)
            f = f[f["gamma_j"] <= np.percentile(f["gamma_j"], 99)]
            f["ind"] = f["naics"].str[:3]
            while True:
                bad = np.zeros(len(f), bool)
                for c in ["ind", "q_at", "q_sale"]:
                    bad |= f.groupby(c)[c].transform("size").values == 1
                if not bad.any():
                    break
                f = f[~bad]
            fit = smf.ols("beta_ai ~ gamma_j + C(ind) + C(q_at) + C(q_sale)", data=f).fit(cov_type="HC1")
            check("T6 delta and SE, independent statsmodels fit",
                  abs(fit.params["gamma_j"] - res["delta"]) < 1e-8 and abs(fit.bse["gamma_j"] - res["se"]) < 1e-8
                  and int(fit.nobs) == res["n"],
                  f"statsmodels {fit.params['gamma_j']:.6f} ({fit.bse['gamma_j']:.6f}, N {int(fit.nobs)}) vs ours "
                  f"{res['delta']:.6f} ({res['se']:.6f}, N {res['n']})")
        except ImportError:
            check("T6 delta and SE, independent statsmodels fit", False, "statsmodels missing")

        # T7 cumulative residualized AI return: independent computation from the raw files, and the generator
        ff = []
        started = False
        for line in open(os.path.join(fake, "F-F_Research_Data_Factors_weekly.csv"), encoding="latin-1"):
            p = [x.strip() for x in line.split(",")]
            if "Mkt-RF" in p:
                started = True
                continue
            if started and p[0].isdigit():
                ff.append([pd.Timestamp(p[0])] + [float(x) / 100 for x in p[1:]])
        ff = pd.DataFrame(ff, columns=["date", "m", "s", "h", "rf"])
        ai = pd.read_csv(os.path.join(fake, "thnq_weekly.csv"), parse_dates=["date"])
        z = ff.merge(ai, on="date")
        z = z[(z["date"] >= "2022-01-01") & (z["date"] <= "2025-12-31")]
        X = np.column_stack([np.ones(len(z)), z[["m", "s", "h"]].values])
        y = (z["ret"] - z["rf"]).values
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        tilde = y - X[:, 1:] @ b[1:]
        cum = float(tilde[(z["date"] >= "2022-11-01").values].sum())
        check("T7a cumulative residualized AI return, independent computation", abs(cum - res["cum_resid_ai"]) < 1e-9,
              f"independent {cum:.6f} vs ours {res['cum_resid_ai']:.6f}")
        check("T7b cumulative residualized AI return vs generator (within 0.06)",
              abs(res["cum_resid_ai"] - truth["cum_true"]) < 0.06,
              f"ours {res['cum_resid_ai']:.4f} vs generator {truth['cum_true']:.4f}")
        check("T7c weeks in the window", res["n_weeks_window"] == truth["weeks_in_window"],
              f"ours {res['n_weeks_window']} vs {truth['weeks_in_window']}")

    # T8 a missing input gives a clear stop
    broken = os.path.join(tmp, "broken")
    shutil.copytree(fake, broken, ignore=shutil.ignore_patterns("thnq_weekly.csv", "*.gz"))
    r2 = subprocess.run([sys.executable, os.path.join(a.code, "run_all.py"), broken, os.path.join(tmp, "o2")],
                        env=env, capture_output=True, text=True)
    check("T8 missing input stops with a message", r2.returncode != 0 and "STOP" in (r2.stderr + r2.stdout),
          (r2.stderr + r2.stdout).strip().splitlines()[-1][:120] if (r2.stderr + r2.stdout).strip() else "")

    # T9 equations (10) and (15) on the values the paper prints (Section 3.4, pages 24 to 26)
    sys.path.insert(0, a.code)
    import importlib
    settings = importlib.import_module("settings")
    pipeline = importlib.import_module("pipeline")
    inv = pipeline.inversion(1.24, 0.111, 0.0116, 0.229, settings.SETTINGS)
    for name, ours, printed, digits in [("Sigma", inv["Sigma"], 1.70, 2), ("delta_S", inv["delta_S"], 0.87, 2),
                                         ("kappa", inv["kappa"], 1.42, 2), ("gain, percent", 100 * inv["gain"], 32.6, 1)]:
        # a comparison with the paper, reported as MATCH or MISS; it does not decide whether the code passes
        lines.append(f"{'MATCH' if match_rule(ours, printed, digits) else 'MISS'}\tT9 {name} from printed inputs "
                     f"(match rule)\tours {ours:.4f} vs printed {printed}")
    inv2 = pipeline.inversion(1.24, 0.111, 0.0116, 0.229, dict(settings.SETTINGS, alpha_source="from_ratio"))
    lines.append(f"INFO\tT9 diagnostic: alpha from 1.25 x 0.297 = {inv2['alpha']:.5f} gives kappa {inv2['kappa']:.4f} "
                 f"and gain {100 * inv2['gain']:.2f} percent")

    # T10 the language-model step writes its attachment and reads the prompt from the paper's text
    if a.paper:
        so = os.path.join(tmp, "semis")
        r3 = subprocess.run([sys.executable, os.path.join(a.code, "semis_classify.py"), fake, a.paper, so],
                            env=env, capture_output=True, text=True)
        okf = r3.returncode == 0 and os.path.exists(os.path.join(so, "firms_for_semiconductor_classification.csv"))
        n6 = len(pd.read_csv(os.path.join(so, "firms_for_semiconductor_classification.csv"))) if okf else -1
        pr = open(os.path.join(so, "semiconductor_prompt.txt")).read() if okf else ""
        check("T10 semiconductor step: firms at row 7 and prompt read, no model called",
              okf and n6 == truth["counts"][5] and "semiconductor_related" in pr and "no model called" in r3.stdout,
              f"attachment rows {n6} vs firms after row 6 {truth['counts'][5]}; prompt {len(pr)} characters")

    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
