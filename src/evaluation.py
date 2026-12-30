"""Task 3: gold-set evaluation, error analysis, Cohen's kappa.

Terms
  answered            the extractor produced a decision for the field (a value, or an explicit 'unavailable')
  correct             answered and equal to the gold value (gold 'unavailable' is matched by 'unavailable')
  wrong answer        answered but different from gold
  silent error        a wrong answer that carried no flag / was not caught by validation
  coverage            answered / total fields
  accuracy (overall)  correct / total fields
  accuracy (answered) correct / answered
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

import pandas as pd

TOL = 0.005


def load_gold(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"source_page_printed": str})
    df["gold_value_inr_crore"] = pd.to_numeric(df["gold_value_inr_crore"], errors="coerce")
    return df


def records_to_answers(records) -> dict[tuple[str, str], tuple[Optional[float], str]]:
    """{(metric, FY): (value or None, outcome)} for consolidated records."""
    return {(r.metric, r.financial_year): (r.value, r.verification_status)
            for r in records if r.scope == "consolidated"}


def naive_to_answers(d: dict) -> dict[tuple[str, str], tuple[Optional[float], str]]:
    return {k: (v, "no_validation") for k, v in d.items()}


def compare(gold: pd.DataFrame, answers: dict) -> pd.DataFrame:
    rows = []
    for g in gold.itertuples():
        key = (g.metric, g.financial_year)
        gv = None if pd.isna(g.gold_value_inr_crore) else float(g.gold_value_inr_crore)
        if key not in answers:
            res, ev, outcome, status = "no_answer", None, None, "no_answer"
        else:
            ev, outcome = answers[key]
            if gv is None:
                res = "correct" if ev is None else "wrong"
            else:
                res = "correct" if (ev is not None and abs(ev - gv) <= TOL) else "wrong"
            status = res
        silent = (res == "wrong") and (outcome in ("accepted", "extracted", "no_validation"))
        rows.append({"field_id": g.field_id, "metric": g.metric, "financial_year": g.financial_year,
                     "gold": gv, "extracted": ev, "validation_outcome": outcome, "result": status,
                     "silent_error": bool(silent), "source_page_printed": g.source_page_printed})
    return pd.DataFrame(rows)


def summarise(cmp: pd.DataFrame, extractor_name: str) -> dict:
    n = len(cmp)
    answered = int((cmp.result != "no_answer").sum())
    correct = int((cmp.result == "correct").sum())
    wrong = int((cmp.result == "wrong").sum())
    silent = int(cmp.silent_error.sum())
    return {
        "extractor": extractor_name, "n_gold_fields": n, "answered": answered, "correct": correct,
        "wrong_answers": wrong, "no_answer": n - answered, "silent_errors": silent,
        "coverage": answered / n if n else float("nan"),
        "accuracy_overall": correct / n if n else float("nan"),
        "accuracy_on_answered": correct / answered if answered else float("nan"),
        "silent_error_rate_on_answered": silent / answered if answered else float("nan"),
    }


# error taxonomy: metric-level knowledge of why a field fails (used for the error table)
KNOWN_CAUSES = {
    "label_collision": {"nc_investments", "current_investments", "nc_borrowings", "current_borrowings"},
    "merged_row": {"other_current_assets", "current_tax_assets_net"},
    "control_char_in_label": {"changes_in_inventories"},
    "dash_marker": {"exceptional_items"},
}
CAUSE_TEXT = {
    "label_collision": ("same label printed under non-current and current sections; label-only lookup keeps the last row",
                        "value of one section stored under the other section's metric; balance-sheet splits break"),
    "merged_row": ("two statement rows merged into one text line by the PDF text layer",
                   "row dropped; current-asset sum and working capital (X1) become unreliable"),
    "control_char_in_label": ("stray control character inside the label text breaks exact label matching",
                              "expense row missing; total-expense identity cannot be checked"),
    "dash_marker": ("'-' printed for nil in one column; number-only regex rejects the whole row",
                    "the other year's value is lost too"),
}


def error_table(cmp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    bad = cmp[cmp.result != "correct"]
    for r in bad.itertuples():
        cause = next((k for k, ms in KNOWN_CAUSES.items() if r.metric in ms), "other")
        src, cons = CAUSE_TEXT.get(cause, ("not classified", "not classified"))
        rows.append({"error_type": r.result + (" (silent)" if r.silent_error else ""), "metric": r.metric,
                     "financial_year": r.financial_year, "extracted": r.extracted, "gold": r.gold,
                     "likely_cause_class": cause, "likely_source": src, "consequence": cons})
    return pd.DataFrame(rows)


def error_frequency(tbl: pd.DataFrame) -> pd.DataFrame:
    if tbl.empty:
        return pd.DataFrame(columns=["likely_cause_class", "n_fields"])
    return (tbl.groupby("likely_cause_class").size().reset_index(name="n_fields")
            .sort_values("n_fields", ascending=False).reset_index(drop=True))


def cohens_kappa(a: list, b: list) -> float:
    """Cohen's kappa for two annotators' categorical labels (same items, same order)."""
    if len(a) != len(b) or not a:
        raise ValueError("annotation lists must be non-empty and the same length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(a) | set(b))
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)
