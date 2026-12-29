"""Planted errors: each is applied to a copy of code/, then test/test_all.py runs on that copy and must FAIL.

  python3 test/plant_errors.py [--fake <made-up folder>]

Writes out/planted.txt: each error, whether the tests caught it, and which checks failed.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PLANTS = [
    ("P1 wrong filter: financial firms kept (SIC 6000-6999 not dropped)", "pipeline.py",
     'keep = ~sic.between(S["sic_drop_low"], S["sic_drop_high"])', 'keep = sic.notna() | sic.isna()'),
    ("P2 wrong weight: Revelio weights ignored in the payroll share", "pipeline.py",
     'p["pay"] = p["weight"] * p["salary"] * p["frac"]', 'p["pay"] = p["salary"] * p["frac"]'),
    ("P3 wrong merge key: Revelio positions merged on rcid as if it were gvkey", "pipeline.py",
     'p = p.merge(rmap[["rcid", "gvkey"]], on="rcid", how="inner")', 'p = p.assign(gvkey=p["rcid"].astype(str))'),
    ("P4 wrong aggregation: economy-wide gamma as a simple mean", "pipeline.py",
     'gbar = float((wt * g["gamma_j"]).sum())', 'gbar = float(g["gamma_j"].mean())'),
    ("P5 intercept dropped from the residualized AI return", "pipeline.py",
     'tilde = e + b[0] if S["resid_keep_intercept"] else e', 'tilde = e'),
    ("P6 wrong merge key in returns: betas matched to firms in reverse order", "pipeline.py",
     'return pd.Series(B[1], index=permnos, name="beta_ai")', 'return pd.Series(B[1][::-1], index=permnos, name="beta_ai")'),
    ("P7 Revelio window not applied (positions of any year)", "pipeline.py",
     'p = p[(p["startdate"] <= y1) & (end >= y0)]', 'p = p[(p["startdate"] <= y1) | (end >= y0)]'),
    ("P8 wrong filter: Revelio size trim left out", "pipeline.py",
     'firms = firms[firms["emp"] >= cut]', 'firms = firms[firms["emp"] > 0]'),
    # added by the second check (29 December 2026); P11 passed the tests until T2b was added
    ("P9 wrong window: equation (15) summed from the panel start, not November 2022", "pipeline.py",
     'win = out[(out["date"] >= start) & (out["date"] <= pd.Timestamp(S["window_end"]))]',
     'win = out[(out["date"] <= pd.Timestamp(S["window_end"]))]'),
    ("P10 wrong weight: second stage weighted by 2021 sales", "pipeline.py",
     'b, se, n = ols_hc1(f["beta_ai"].values, X)',
     'wq = np.sqrt(f["sale21"].fillna(f["avg_sale"]).clip(lower=1e-9).values); '
     'b, se, n = ols_hc1(f["beta_ai"].values * wq, X * wq[:, None])'),
    ("P11 wrong measure: size trim on an unweighted head count, not Revelio-weighted employment", "pipeline.py",
     'p["emp"] = p["weight"]', 'p["emp"] = 1.0'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", default=None)
    a = ap.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               NUMEXPR_MAX_THREADS="2", POLARS_MAX_THREADS="2")
    tmp = tempfile.mkdtemp()
    fake = a.fake
    if fake is None:
        fake = os.path.join(tmp, "fake")
        subprocess.run([sys.executable, os.path.join(ROOT, "code", "make_fake.py"), fake, "307"], check=True,
                       env=env, stdout=subprocess.DEVNULL)
    out, all_caught = [], True
    for name, fname, old, new in PLANTS:
        cdir = os.path.join(tmp, "code_" + name.split()[0])
        shutil.copytree(os.path.join(ROOT, "code"), cdir, ignore=shutil.ignore_patterns("__pycache__"))
        path = os.path.join(cdir, fname)
        src = open(path).read()
        if src.count(old) != 1:
            out.append(f"NOT PLANTED\t{name}\tthe line to change was not found once")
            all_caught = False
            continue
        open(path, "w").write(src.replace(old, new))
        r = subprocess.run([sys.executable, os.path.join(HERE, "test_all.py"), "--code", cdir, "--fake", fake,
                            "--out", os.path.join(tmp, "checks_" + name.split()[0] + ".txt")],
                           env=env, capture_output=True, text=True)
        failed = [l.split("\t")[1] for l in r.stdout.splitlines() if l.startswith("FAIL")]
        stop = " ".join(l.split("\t")[2] for l in r.stdout.splitlines() if l.startswith("FAIL\tT0"))
        caught = r.returncode != 0 and len(failed) > 0
        all_caught &= caught
        out.append(f"{'CAUGHT' if caught else 'MISSED'}\t{name}\tfailed: {'; '.join(f.split(' (')[0] for f in failed)}"
                   + (f" [{stop.strip()[-90:]}]" if stop else ""))
        if failed == ["T0 the chain runs"] and "semiconductor" in stop:
            # the chain stopped; run again with the semiconductor guard off, so that a check on numbers must catch it
            r = subprocess.run([sys.executable, os.path.join(HERE, "test_all.py"), "--code", cdir, "--fake", fake,
                                "--switch", "semis_missing='keep'",
                                "--out", os.path.join(tmp, "checks_" + name.split()[0] + "k.txt")],
                               env=env, capture_output=True, text=True)
            failed = [l.split("\t")[1] for l in r.stdout.splitlines() if l.startswith("FAIL")]
            stop2 = " ".join(l.split("\t")[2] for l in r.stdout.splitlines() if l.startswith("FAIL\tT0"))
            # caught when a check on numbers fails, or when the chain stops for a reason other than the guard
            caught = r.returncode != 0 and (any(not f.startswith("T0") for f in failed)
                                            or (stop2 != "" and "semiconductor" not in stop2))
            all_caught &= caught
            out.append(f"{'CAUGHT' if caught else 'MISSED'}\t{name}, guard off\tfailed: "
                       f"{'; '.join(f.split(' (')[0] for f in failed)}" + (f" [{stop2.strip()[-90:]}]" if stop2 else ""))
    shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(ROOT, "out", "planted.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))
    print("ALL CAUGHT" if all_caught else "SOME MISSED")
    sys.exit(0 if all_caught else 1)


if __name__ == "__main__":
    main()
