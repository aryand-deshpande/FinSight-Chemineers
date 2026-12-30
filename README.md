# FinSight Week 3 - Financial Data Reliability & Credit Risk Engine

Assigned company: **Deepak Nitrite Limited (DNL)**. Source: *Annual Integrated Report 2025-26*, **consolidated** statements, two years (FY2026 = year ended 31 Mar 2026, FY2025). Money unit: **INR crore**.

The pipeline reads statement lines from the annual report text, normalises them into traceable records, validates them with accounting rules, scores extraction quality against a gold set, and calculates an Altman Z'' credit-risk screening score.

## Run it

```bash
pip install -r requirements.txt
python -m src.run_pipeline          # regenerates data/normalised_data.csv and everything in outputs/
pytest -q                           # 24 tests
jupyter nbconvert --to notebook --execute notebooks/statistical_analysis.ipynb   # optional re-run (Task 4)
```

To rebuild the source excerpts from the full report text (not included, 1.3 MB):
`python src/make_excerpts.py <DNL-AR-2025-26.pdf.txt>`

## Structure

```
data/raw_or_source_data/dnl_ar_excerpts.txt   verbatim excerpts of the report text, with source line ranges and inferred printed pages
data/gold_set.csv                             42 reference fields (21 metrics x 2 years)  -- PENDING YOUR VERIFICATION
data/normalised_data.csv                      every extracted record with page, line, scope, flags
src/normalisation.py   number / unit / financial-year normalisation + Pydantic record        (Task 1)
src/extraction.py      robust extractor, naive baseline extractor, rating extraction         (Task 1, 3)
src/validation.py      identities, completeness, scope/year/unit rules, retry/review/abstain  (Task 2)
src/injection.py       six deliberately injected errors (simulated)                           (Task 2)
src/evaluation.py      gold-set comparison, error taxonomy, Cohen's kappa                     (Task 3)
src/credit_risk.py     Altman Z'' with sensitivity variants                                   (Task 5)
src/run_pipeline.py    runs everything, writes outputs
notebooks/statistical_analysis.ipynb          simulation notebook (SIMULATED data only)       (Task 4)
tests/test_core_functions.py                  24 tests
outputs/validation_results.csv   per-record outcome (accepted / flagged / rejected) with reasons
outputs/validation_checks.csv    every check with left/right side, difference, tolerance
outputs/injected_error_tests.csv evidence that injected errors are caught
outputs/evaluation_metrics.csv   coverage, accuracy, silent errors (pipeline extractor and baseline)
outputs/credit_risk_results.csv  X1-X4, Z'', zone, rating comparison, three variants
report.pdf                       short report
```

## Verified facts, calculated outputs, simulated data, assumptions

| Category | What |
|---|---|
| Actual report data | statement lines, Note 19, ratio note, narrative figures, ICRA rating, each with source line and inferred page |
| Calculated | validation identities, derived EBITDA, Z'' and its inputs, evaluation metrics |
| Simulated | everything in the notebook; the injected-error cases (`data_origin = simulated_test`) |
| Assumptions | EBIT = profit before exceptional items and tax + finance costs; equity includes non-controlling interest; identity tolerance 0.05 crore; the brief's Z'' formula is used without an added constant |

## Key results

- 146 records; 145 accepted, 1 flagged (MD&A narrative calls 770 Cr "Profit Before Tax", but 770 is profit *before exceptional items*; statutory PBT is 757.09). 41 of 42 checks pass.
- The derived EBITDA (after lease interest) reconciles exactly to the company's disclosed 973.09 / 1,087.51.
- All six injected errors are detected.
- Z'': **7.39 (FY2025), 6.16 (FY2026)**, both Safe (> 2.6). Published rating in the report: [ICRA]AA (Stable) long-term, [ICRA]A1+ short-term; rating date not stated in the extracted text.

## Known limitations (please read)

1. **Page numbers are inferred** from page footers in the text file (balance sheet 403, P&L 404, Note 19 430, ratio note 446, rating 319). Confirm them in the PDF.
2. **Cohen's kappa is not computed**: there is one annotator. The function exists and is tested. A second person annotating the same 42 fields would let you compute it.
3. The baseline extractor was written for this project to show error classes; it is not an external tool.
4. Retry recovers injected faults because it re-reads an intact source. It would not fix a systematic parsing error.
5. Z'' is a screening model on book values, with two years of data. It does not replace a rating.

## AI assistance

The code, tests, notebook, and report were drafted with AI assistance (Claude). 
