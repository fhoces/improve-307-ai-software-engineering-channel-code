"""One command: python3 code/run_all.py <inputs folder> [<out folder>] [switch=value ...]

Runs the whole chain of code/pipeline.py and writes, in the out folder:
  counts.tsv     firms left after each filter of Table A.2
  results.json   delta (Table 1 column 4), its robust SE, gamma, its variance, Sigma, delta_S, kappa, the cumulative
                 residualized AI-index return and the gain of equation (15)
  choices.tsv    every switch with its value and its place in the paper
  firm_betas.csv the firm-level objects of the regression sample (made-up data only: never publish a real one)
"""
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from settings import SETTINGS  # noqa: E402
import pipeline  # noqa: E402

PLACES = {
    "panel_start": "Section 3.1 page 17", "panel_end": "Section 3.1 page 17",
    "link_types": "Table A.2 row 1", "link_prims": "Table A.2 row 1", "link_active": "Table A.2 row 1",
    "sic_drop_low": "Table A.2 row 2", "sic_drop_high": "Table A.2 row 2",
    "revelio_year": "Section 3.1 page 17", "revelio_window": "Section 3.1 page 17 (not stated how)",
    "swe_label": "Section 3.1, footnote 11", "avg_first_year": "Table A.2 row 4", "avg_last_year": "Table A.2 row 4",
    "comp_screen": "not stated (usual Compustat screen)", "week_key": "not stated (French weeks end Friday)",
    "etf_match": "Table A.2 row 6 (key not stated)", "semis_missing": "Table A.2 row 7, Appendix C.5",
    "naics2_drop": "Table A.2 row 8", "size_trim_pct": "Table A.2 row 9", "pctile_method": "not stated",
    "share_trim_pct": "Section 3.2 page 18, Table 1 notes", "quintile_sample": "Section 3.2 (sample not stated)",
    "drop_singletons": "Table 1 notes", "industry_digits": "Table 1 column 4", "se_type": "Section 3.2 page 18",
    "resid_keep_intercept": "footnote 19", "window_start": "equation (15), 'November 2022'",
    "window_end": "equation (15)", "gamma_sample": "Section 3.4 pages 24-25 (filters not all stated)",
    "gamma_sales_year": "Section 3.4", "sigma": "Section 3.4", "epsilon": "Section 3.4",
    "alpha_source": "Section 3.4 (0.372 printed; 1.25 x 0.297 = 0.37125)", "alpha_printed": "Section 3.4",
    "labor_to_gross_output": "Section 3.4 (KLEMS, year not stated)",
}

# Choices fixed in pipeline.py, not switches; listed by the second check (29 December 2026).
FIXED = [
    ("link_tiebreak (fixed)", "one link per gvkey: primary P before C, then the latest link start",
     "Table A.2 row 1 (not stated)"),
    ("row1_needs_crsp (fixed)", "a linked firm counts in row 1 only if its permno has weekly CRSP records",
     "Table A.2 row 1, 'Initial CRSP dataset' (not stated)"),
    ("mcap_end_2021 (fixed)", "abs(prc) x shrout, positive, in a CRSP week dated 25 to 31 December 2021",
     "Table A.2 row 5, 'market capitalization data for the end of 2021' (date not stated)"),
    ("funda_duplicates (fixed)", "after the screen, the first row of each gvkey and fyear is kept",
     "not stated"),
]

def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    inputs = argv[1]
    out = argv[2] if len(argv) > 2 and "=" not in argv[2] else os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "out")
    S = dict(SETTINGS)
    for a in argv[2:]:
        if "=" in a:
            k, v = a.split("=", 1)
            if k not in S:
                raise SystemExit(f"STOP: unknown switch {k}")
            try:
                S[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                S[k] = v
    if not os.path.isdir(inputs):
        raise SystemExit(f"STOP: inputs folder not found: {inputs}")
    os.makedirs(out, exist_ok=True)
    res, counts, firms, tilde = pipeline.run(inputs, S)
    counts.to_csv(os.path.join(out, "counts.tsv"), sep="\t", index=False)
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(out, "choices.tsv"), "w") as fh:
        fh.write("switch\tvalue\tplace_in_paper\n")
        for k, v in S.items():
            fh.write(f"{k}\t{v}\t{PLACES.get(k, '')}\n")
        for k, v, place in FIXED:
            fh.write(f"{k}\t{v}\t{place}\n")
    firms[["gvkey", "permno", "naics", "gamma_j", "emp", "avg_at", "avg_sale", "beta_ai"]].to_csv(
        os.path.join(out, "firm_betas.csv"), index=False)
    print(counts.to_string(index=False))
    print(f"delta = {res['delta']:.4f} (robust SE {res['se']:.4f}), N = {res['n']}")
    print(f"gamma = {res['gamma_bar']:.4f}, var = {res['var_gamma']:.5f}, Sigma = {res['Sigma']:.3f}, "
          f"delta_S = {res['delta_S']:.3f}, kappa = {res['kappa']:.3f}")
    print(f"cumulative residualized AI return = {res['cum_resid_ai']:.4f} over {res['n_weeks_window']} weeks; "
          f"gain (equation 15) = {100 * res['gain']:.2f} percent")


if __name__ == "__main__":
    main(sys.argv)
