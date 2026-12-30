# Improvement report: Sizing the software engineering channel of AI from stock returns

| | |
|---|---|
| Study | The Macroeconomic Effect of AI: Sizing the Software Engineering Channel |
| Authors | Alex Blumenfeld, Jonathon Hazell, Chen Lian and Andreas Schaab, 2026 |
| Version used | NBER Working Paper 35793, September 2026, with its appendices (https://www.nber.org/papers/w35793) |
| Census score before | 2 of 6: method described in detail; no code or data published |
| Census score after | 3 of 6: code of ours written from the paper, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 6.88 dollars at API list prices: 4.19 for the searches, the code and its checks and 2.69 for the second check and this repository |

## 1. Summary
The authors published no code, and the data behind the main result (payrolls from Revelio Labs, stock returns from CRSP, company accounts from Compustat) are sold by vendors. This repository adds code, written from the paper, that runs the whole chain from those firm records to the main number: the nine sample filters, the payroll share of software engineers, the firm-level AI beta, the cross-section regression of Table 1 column 4, and the formulas that turn the slope into the 32.6 percent. The code was tested on made-up files that look like the real ones and has never been run on the authors' data, so the score rises to 3 and not higher.

## 2. What the authors published
The paper, a supplementary appendix and additional materials, posted on the authors' pages and at NBER. No code, no firm-level data, and no list of the 64 semiconductor-related firms dropped from the sample (Table E.3 names the 25 largest). Searched on 29 December 2026: GitHub repositories by title and by topic (none), DataCite (none), Zenodo (none), the pages of Jonathon Hazell and Chen Lian (the paper and its appendices; a replication package is listed only for another paper). Harvard Dataverse was down that week; openICPSR does not answer scripts. The census project's reading of 23 December 2026 had already opened the pages of all four authors and the GitHub accounts of two of them, with the same result. A chart on one author's page shows a rounded monthly series of a related measure; it has no download.

## 3. What was improved
The `code/` folder holds the chain. `settings.py` holds every choice that the paper leaves open as a named switch, with its place in the paper. `pipeline.py` applies the nine filters of Table A.2 in order (active CRSP-Compustat links, non-financial firms, a Revelio match in 2021, positive average assets and sales over 2017 to 2021, a balanced weekly panel for 2022 to 2025 with a market value at the end of 2021, holdings of the two AI funds as of March 2026, semiconductor-related firms, NAICS 51 and 54, the bottom 5 percent of firms by Revelio employment). It computes each firm's payroll share of software engineers in 2021 with Revelio's sampling weights, the AI beta of equation (13) from weekly returns with the three Fama-French factors, and the regression of equation (14) with size quintiles, NAICS3 fixed effects, the trim above the 99th percentile of the payroll share, the drop of singleton groups and robust standard errors. It then builds the residualized AI-index return of footnote 19 (keeping its intercept), sums it from November 2022 to December 2025, computes the sales-weighted payroll share and its variance over all non-financial firms, and applies equations (10) and (15). `run_all.py` runs it all with one command.

The step where the authors asked a language model to flag semiconductor-related firms (Appendix C.5) is in `semis_classify.py`. It writes the file of firms that the prompt describes and reads the prompt from the paper's text at run time. The model sits behind one argument; none is called. The main chain takes the classification as an input file.

The `test/` folder holds the tests and the planted errors. The generator of made-up files is `code/make_fake.py`. It is seeded and rebuilds every made-up file byte for byte, so the larger files need not be kept. No number printed in the paper is used in it: the share of firms that leaves at each filter is a round value of the census project's own.

## 4. How it was checked
The builder ran the checks below on 29 December 2026. A second check by a separate agent the same day changed the made-up files and added tests (last point); the numbers below are from the files as they stand after it.
- On made-up files with a known structure (5,000 linked firms, 1,887 after the nine filters, weekly returns 2022 to 2025): the count after each of the nine filters equals the generator's own count (9 of 9); every payroll share equals the generator's share exactly; the sales-weighted payroll share and its variance equal the generator's; the firm-level AI betas track the generator's betas (correlation 0.96); the slope recovers the generator's slope within three standard errors (0.901, SE 0.080, against 0.9; on a second seed 1.010, SE 0.083); an independent fit with statsmodels gives the same slope, standard error and number of firms to eight decimals; an independent computation of the cumulative residualized AI-index return agrees to nine decimals.
- Eleven planted errors, each in a copy of the code: financial firms kept, Revelio weights ignored, Revelio records merged on the wrong key, the economy-wide payroll share as a simple mean, the intercept dropped from the residualized AI return, betas matched to the wrong firms, positions of any year counted, the size trim left out, the sum of equation (15) started at the start of the panel, the second stage weighted by sales, and the size trim run on an unweighted head count. The tests caught all eleven. The last one passed the builder's tests; the second check added a test of each firm's weighted Revelio employment, which catches it. Three of them first stop at a guard of the semiconductor step; run again with the guard off, the tests on counts and shares catch them too.
- On the values the paper prints (Section 3.4): our formulas give Sigma 1.704 (printed 1.70), delta_S 0.873 (0.87) and kappa 1.420 (1.42). The gain computed from the printed slope 1.24 and the printed cumulative return 22.9 percent is 32.53 percent against the printed 32.6 percent. That is within 4 percent but rounds to 32.5. The 4 percent band would also pass a wrong variant (the slope of Table 1 column 5, 1.28, gives 33.6 percent), so the census rule also asks for the printed digits, and the check is reported as a miss. The printed kappa (1.42) times the printed return (22.9 percent) is itself 32.5 percent, so the gap comes from rounding of the printed inputs. This check is arithmetic on printed results and does not change the score.
- A run from a clean copy of the folder gave identical results and checks.
- Second check (29 December 2026, a separate agent): it wrote its own short version of the filters, the payroll share, equation (13), the regression of Table 1 column 4 and equation (15) from the paper alone, and ran it on the made-up files before reading this code. Its counts after each filter, slope, standard error, number of firms, cumulative return and gain agree with this code to every printed digit, before and after the change below. It found that the generator's shares of firms leaving at each filter were the drop rates of the paper's Table A.2, rounded; it replaced them with round values of its own (the tests do not depend on them), and made the two compressed made-up files rebuild byte for byte. It planted three more errors (listed above) and added the test that one of them needed.

## 5. What it does not do
It does not reproduce the 32.6 percent or the slope of 1.24: that needs the vendors' data. Every number it produces in this repository comes from made-up files and means nothing about AI. It does not rebuild the list of 64 semiconductor-related firms, which the authors did not publish. It does not compute the effect on GDP (3.61 percent), which the paper obtains as the printed payroll share 0.111 times the printed 32.6 percent; that product adds nothing. It does not cover the robustness tables, the monthly series of Figure 2, or the nonlinear solution of the model. The labor share from KLEMS enters as printed (alpha 0.372), because the paper does not name the year of KLEMS it used.

## 6. Choices the paper does not state
Each is a switch in `code/settings.py` and is listed with its value and place in the paper in `out/choices.tsv`. The main ones:
- Which CRSP-Compustat links count as active: link types LU and LC, primary links P and C, active at any day of 2022 to 2025.
- Which Revelio positions count for 2021: any position that overlaps 2021, counted once with its weight and salary. Alternatives: pro-rated by the part of 2021 covered, or active on 31 December 2021.
- How holdings of the AI funds are matched to firms: by ticker.
- How percentiles are computed for the size trim and the payroll-share trim: linear interpolation; firms strictly below the 5th percentile and strictly above the 99th are dropped.
- On which sample size quintiles are computed: the main analysis sample before the 99th-percentile trim.
- Which firms enter the sales-weighted payroll share: non-financial firms with a Revelio match in 2021 and positive 2021 sales.
- Which weeks make up "November 2022 to December 2025": weeks ending from 1 November 2022 to 31 December 2025, summed.
- Alpha: 0.372 as printed; 1.25 times 0.297 (which is 0.37125) is a switch.
- Four smaller choices are fixed in the code rather than switches, and are listed at the end of `out/choices.tsv`: which link is kept when a firm has two, that a firm in row 1 must have CRSP records, the week that gives the market value at the end of 2021, and duplicate Compustat rows.

## 7. How to get the data
- Revelio Labs individual positions with sampling weights and the company map to Compustat identifiers: Revelio Labs, under licence. Not obtained.
- CRSP weekly returns of stocks and of the THNQ fund, and the CRSP-Compustat link table: CRSP, under licence (usually through WRDS). Not obtained.
- Compustat annual fundamentals 2017 to 2021 and the company file (SIC, NAICS, business description): S&P Global, under licence. Not obtained.
- Fama-French weekly factors: free, from Kenneth French's data library.
- Holdings of THNQ and AIQ as of March 2026: the funds' public holdings pages; the copy the authors used is not posted.
- The semiconductor classification: the authors' output of a commercial language model, not published. A user can run `semis_classify.py` with a model of their choice, or supply a list.
The repository holds no data.

## 8. How to run it
Python 3.11 with numpy and pandas (statsmodels for one test). Commands, from the folder:
- `python3 code/make_fake.py inputs/fake 307` builds the made-up files.
- `python3 code/run_all.py inputs/fake out` runs the chain. With the real files in a folder of the same layout and names, give that folder instead. A switch is changed on the command line, for example `revelio_window='prorated'`.
- `python3 test/test_all.py` runs the tests; `python3 test/plant_errors.py` runs the planted errors.
- `python3 code/semis_classify.py <inputs> <paper text> <out>` writes the file for the language-model step and calls no model.

## 9. Files
No original files: the authors published none. Improved: `code/` (settings, pipeline, one-command runner, the language-model step, the generator of made-up files), `test/` (tests and planted errors), `out/` (counts, results, choices, checks and planted-error results, all from made-up files), `inputs/SOURCES.tsv` (each input and where it comes from).

## Note of 29 December 2026: the 10 percent match rule

On 29 December 2026 the project lead changed the census project's match rule: a re-run number matches when it is within 10 percent of the printed number and in the same direction. The condition that it also round to the printed digits was dropped, and a printed bound is compared as the printed number. The rules for a match stated in this file are those in force when it was written (within 4 percent, and in some cases rounding to the printed digits). Under the new rule the level of this study, 3 of 6, does not change.
