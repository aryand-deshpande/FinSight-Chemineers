"""Run the whole pipeline and write data/ and outputs/ files.

    python -m src.run_pipeline            (from the Week3_FinSight folder)

Inputs : data/raw_or_source_data/dnl_ar_excerpts.txt   (verbatim excerpts of the annual report text)
         data/gold_set.csv                              (hand-transcribed reference values)
Outputs: data/normalised_data.csv, outputs/*.csv, outputs/figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .credit_risk import credit_risk_table, interpret
from .evaluation import (compare, error_frequency, error_table, load_gold, naive_to_answers,
                         records_to_answers, summarise)
from .extraction import extract_all, extract_naive, extract_rating, load_blocks
from .injection import run_injection_suite
from .normalisation import records_to_frame
from .validation import validate

ROOT = Path(__file__).resolve().parents[1]
EXCERPTS = ROOT / "data" / "raw_or_source_data" / "dnl_ar_excerpts.txt"
GOLD = ROOT / "data" / "gold_set.csv"


def main() -> dict:
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)

    blocks = load_blocks(EXCERPTS)
    records = extract_all(EXCERPTS)

    # Task 1 - normalised dataset (before validation)
    records_to_frame(records).to_csv(ROOT / "data" / "normalised_data.csv", index=False)

    # Task 2 - validation
    rep = validate(records, blocks)
    rep.records_frame().to_csv(out / "validation_results.csv", index=False)
    rep.checks_frame().to_csv(out / "validation_checks.csv", index=False)
    inj = run_injection_suite(records, blocks)
    inj.to_csv(out / "injected_error_tests.csv", index=False)

    # Task 3 - gold-set evaluation (robust extractor vs naive baseline)
    gold = load_gold(str(GOLD))
    c_rob = compare(gold, records_to_answers(rep.records))
    c_nai = compare(gold, naive_to_answers(extract_naive(blocks)))
    metrics = pd.DataFrame([summarise(c_rob, "robust_extractor"), summarise(c_nai, "naive_baseline")])
    metrics["cohens_kappa"] = "not computed: only one annotator (annotator_1) available"
    metrics.to_csv(out / "evaluation_metrics.csv", index=False)
    err = error_table(c_nai)
    err.to_csv(out / "error_analysis_naive_baseline.csv", index=False)
    error_frequency(err).to_csv(out / "error_frequency_naive_baseline.csv", index=False)
    c_rob.to_csv(out / "gold_comparison_robust.csv", index=False)
    c_nai.to_csv(out / "gold_comparison_naive.csv", index=False)

    # Task 5 - credit risk
    rating = extract_rating(blocks["credit_rating_disclosure"])
    cr = credit_risk_table(rep.records, rating)
    cr.to_csv(out / "credit_risk_results.csv", index=False)
    (out / "credit_risk_interpretation.txt").write_text(interpret(cr) + "\n", encoding="utf-8")

    try:
        _figure(cr, out / "figures" / "z_score_components.png")
    except Exception as exc:                      # plotting is optional for the data outputs
        print("figure skipped:", exc)

    return {"records": rep.records, "validation": rep.records_frame(), "checks": rep.checks_frame(),
            "injection": inj, "metrics": metrics, "errors": err, "credit": cr}


def _figure(cr: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = cr[(cr.variant == "primary") & (cr.status == "computed")].sort_values("financial_year")
    fig, ax = plt.subplots(figsize=(6, 4.0))
    bottom = [0.0] * len(p)
    colors = ["#4C78A8", "#72B7B2", "#F58518", "#9D755D"]
    for k, (col, label) in enumerate([("term1", "6.56·X1 working capital"), ("term2", "3.26·X2 retained earnings"),
                                      ("term3", "6.72·X3 EBIT"), ("term4", "1.05·X4 equity/liabilities")]):
        ax.bar(p.financial_year, p[col], bottom=bottom, label=label, color=colors[k])
        bottom = [b + v for b, v in zip(bottom, p[col])]
    ax.axhline(2.6, color="black", ls="--", lw=1)
    ax.text(1.45, 2.7, "Safe above 2.6", ha="right", fontsize=8)
    for x, z in zip(p.financial_year, p.Z_double_prime):
        ax.text(x, z + 0.1, f"{z:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("Altman Z'' (stacked contributions)")
    ax.set_title("Deepak Nitrite - consolidated Z'' by year")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
    print("pipeline complete")
