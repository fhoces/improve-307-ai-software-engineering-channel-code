# Improvement of "The Macroeconomic Effect of AI: Sizing the Software Engineering Channel" (Blumenfeld, Hazell, Lian and Schaab)

NBER working paper 35793, 2026, https://www.nber.org/papers/w35793

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written by the
census project from the paper, that goes from firm records of the kind the paper describes (payrolls by occupation, weekly stock returns,
company accounts, an index of AI stocks) through the paper's sample filters, each firm's exposure to AI news, the cross-section regression of
that exposure on the payroll share of software engineers, and the paper's equations to the implied rise in software engineering
productivity. The payroll, return and accounts data are sold by commercial vendors, so the code has run only on made-up files and the paper's
32.6 percent is not computed. The step that uses a language model to pick semiconductor firms is written with the model behind one argument
and calls none. Choices the paper leaves open are named switches in `improved/code/settings.py`. Everything is in `improved/`. It holds none
of the authors' files.

## Where to get the original materials

- **The paper**: https://www.nber.org/papers/w35793.
- **The data**: Revelio Labs, CRSP and Compustat (commercial), the Fama and French factors (public), and the index of AI stocks the paper names.

## Running

Python 3 with numpy, pandas and statsmodels. From `improved/`:

    python3 code/make_fake.py inputs/fake 307
    python3 code/run_all.py inputs/fake out
    python3 test/test_all.py
    python3 test/plant_errors.py

The made-up files are rebuilt byte for byte from the seed and are not stored here.
