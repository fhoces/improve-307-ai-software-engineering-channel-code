"""Table A.2 row 7: the language-model step that flags semiconductor-related firms (paper, Section 3.1 footnote 12 and
Appendix C.5). The authors used a commercial model; this build calls none.

  python3 code/semis_classify.py <inputs folder> <paper text file> <out folder>

Writes the file the prompt names as its attachment (firms_for_semiconductor_classification.csv: GVKEY, ticker, company
name, NAICS code, end-of-2021 market cap, Compustat business description) for the firms that reach row 7, and the prompt
itself, read at run time from the paper's text (Appendix C.5), never typed here. `classify(..., model=None)` stops after
that. A caller who has a model passes a function model(prompt, csv_text) -> csv_text; its answer must carry the columns
semiconductor_related, semiconductor_category and semiconductor_reason, and becomes the input file
semiconductor_classification.csv of code/run_all.py.
"""
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from settings import SETTINGS  # noqa: E402
import pipeline  # noqa: E402

START = "LLM Prompt for Classifying Firms as Semiconductor-Related"
END = "Keep the output row order unchanged."


def read_prompt(paper_text):
    t = open(paper_text, encoding="utf-8").read()
    i = t.find(START)
    j = t.find(END, i)
    if i < 0 or j < 0:
        raise SystemExit("STOP: prompt of Appendix C.5 not found in the paper text")
    return t[i + len(START):j + len(END)].strip()


def firms_at_row7(inputs, S):
    d = pipeline.load(inputs, need_semis=False)
    # the row-6 sample: rows 1 to 6 of pipeline.build_sample
    lk = pipeline.links(d["ccm"], S)
    comp = pipeline.compustat_firm(d["company"], d["funda"], S)
    f = lk.merge(comp, on="gvkey").merge(pipeline.revelio_firm(d["pos"], d["rmap"], S), on="gvkey")
    f = f[~f["sic_num"].between(S["sic_drop_low"], S["sic_drop_high"])]
    f = f[(f["avg_at"] > 0) & (f["avg_sale"] > 0)]
    bal, _ = pipeline.balanced_firms(d["crsp"], d["ff"], S)
    f = f[f["permno"].isin(bal)]
    f = f[~f["tic"].astype(str).str.upper().isin(set(d["etf"]["ticker"].astype(str).str.upper()))]
    c = d["crsp"]
    e = c[(c["date"] > "2021-12-24") & (c["date"] <= "2021-12-31")].copy()
    e["mktcap_2021"] = e["prc"].abs() * e["shrout"]
    f = f.merge(e[["permno", "mktcap_2021"]], on="permno", how="left")
    return f[["gvkey", "tic", "conm", "naics", "mktcap_2021", "busdesc"]]


def classify(inputs, paper_text, out, model=None, S=SETTINGS):
    os.makedirs(out, exist_ok=True)
    att = firms_at_row7(inputs, S)
    att.to_csv(os.path.join(out, "firms_for_semiconductor_classification.csv"), index=False)
    prompt = read_prompt(paper_text)
    with open(os.path.join(out, "semiconductor_prompt.txt"), "w") as fh:
        fh.write(prompt + "\n")
    if model is None:
        print(f"{len(att)} firms written for classification; no model called (model=None).")
        return None
    answer = pd.read_csv(io.StringIO(model(prompt, att.to_csv(index=False))), dtype={"gvkey": str})
    need = {"semiconductor_related", "semiconductor_category", "semiconductor_reason"}
    if not need <= set(answer.columns) or len(answer) != len(att):
        raise SystemExit("STOP: the model's answer lacks a column or a row")
    answer.to_csv(os.path.join(out, "semiconductor_classification.csv"), index=False)
    return answer


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    classify(sys.argv[1], sys.argv[2], sys.argv[3], model=None)
