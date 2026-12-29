"""Every open choice of the build, one named switch each, with its place in the paper.

Paper: Blumenfeld, Hazell, Lian and Schaab, "The Macroeconomic Effect of AI: Sizing the Software Engineering Channel",
NBER Working Paper 35793 (September 2026). Defaults are those written in log/frozen.txt before any run.
"""

SETTINGS = {
    # Sample period of the stock-price panel (Section 3.1, "from the start of 2022 to the end of 2025").
    "panel_start": "2022-01-01",
    "panel_end": "2025-12-31",

    # C1. Table A.2 row 1, "Initial CRSP dataset (active GVKEY links)".
    "link_types": ["LU", "LC"],
    "link_prims": ["P", "C"],
    "link_active": "panel",            # "panel": active on any day of the panel; "end2021": active on 2021-12-31

    # C2. Table A.2 row 2, drop SIC 6000-6999 (Compustat header sic).
    "sic_drop_low": 6000,
    "sic_drop_high": 6999,

    # C3, C4, C5. Section 3.1 page 17 and footnote 11: payroll share of "Software Engineer" in 2021, Revelio weights.
    "revelio_year": 2021,
    "revelio_window": "overlap",       # "overlap" | "prorated" | "dec31"
    "swe_label": "Software Engineer",

    # C6. Table A.2 row 4, averages of assets and sales over 2017-2021, missing years ignored, strictly positive.
    "avg_first_year": 2017,
    "avg_last_year": 2021,
    "comp_screen": True,               # indfmt INDL, datafmt STD, popsrc D, consol C

    # C7. Table A.2 row 5, balanced weekly panel and market cap at the end of 2021.
    "week_key": "isoweek",

    # C8. Table A.2 row 6, holdings of THNQ or AIQ as of March 2026, matched by ticker.
    "etf_match": "ticker",

    # C9. Table A.2 row 7, semiconductor-related firms (language-model classification, Appendix C.5), taken as a file.
    "semis_missing": "error",          # "error" | "keep"

    # C10. Table A.2 row 8, NAICS 51 and 54.
    "naics2_drop": ["51", "54"],

    # C11. Table A.2 row 9, bottom 5 percent of total Revelio employment.
    "size_trim_pct": 5.0,
    "pctile_method": "linear",         # numpy percentile method

    # C12. Section 3.2 page 18: trim above the 99th percentile of the payroll share in the main analysis sample.
    "share_trim_pct": 99.0,

    # C13. Section 3.2: quintiles of average 2017-2021 sales and assets.
    "quintile_sample": "main",         # "main": the row-9 sample before the trim; "regression": after the trim

    # C14. Table 1 notes: singleton fixed-effect groups dropped.
    "drop_singletons": True,

    # C16. Table 1 column 4: NAICS3 fixed effects plus size quintiles; robust SE.
    "industry_digits": 3,
    "se_type": "HC1",

    # C17, C18. Footnote 19 and equation (15).
    "resid_keep_intercept": True,
    "window_start": "2022-11-01",      # or "chatgpt": the week holding 2022-11-30
    "window_end": "2025-12-31",

    # C19. Section 3.4: sales-weighted gamma and its variance over the all-sector sample.
    "gamma_sample": "row3",            # "row3" | "row4"
    "gamma_sales_year": 2021,

    # C20 and calibration, Section 3.4.
    "sigma": 1.6,
    "epsilon": 5.0,
    "alpha_source": "printed",         # "printed" | "from_ratio"
    "alpha_printed": 0.372,
    "labor_to_gross_output": 0.297,
}
