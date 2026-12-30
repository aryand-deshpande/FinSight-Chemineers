"""Task 2 evidence: deliberately injected errors and whether the validator catches them.

Each case modifies a COPY of the clean records. Injected data is SIMULATED test data and is never
written to the actual-report dataset.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from .normalisation import FinancialRecord
from .validation import validate


def _find(recs, metric, fy):
    for i, r in enumerate(recs):
        if r.metric == metric and r.financial_year == fy and r.scope == "consolidated":
            return i
    raise KeyError((metric, fy))


def decimal_shift(recs):
    i = _find(recs, "total_current_assets", "FY2026")
    recs[i] = recs[i].model_copy(update={"value": recs[i].value * 10})
    return recs, "total_current_assets FY2026 multiplied by 10 (decimal-point shift)", ("total_current_assets", "FY2026")


def standalone_value_as_consolidated(recs):
    i = _find(recs, "reported_ebitda_excl_oi_exceptional", "FY2026")
    recs[i] = recs[i].model_copy(update={"value": 219.97})   # standalone EBITDA from the same report
    return recs, "consolidated EBITDA replaced by the STANDALONE figure 219.97 (scope confusion)", \
        ("reported_ebitda_excl_oi_exceptional", "FY2026")


def standalone_record_added(recs):
    base = recs[_find(recs, "total_assets", "FY2026")]
    extra = base.model_copy(update={"scope": "standalone", "value": 3228.30})
    recs.append(extra)
    return recs, "an extra record labelled scope=standalone enters the consolidated dataset", ("total_assets", "FY2026")


def year_label_swap(recs):
    i, j = _find(recs, "total_assets", "FY2026"), _find(recs, "total_assets", "FY2025")
    recs[i] = recs[i].model_copy(update={"financial_year": "FY2025"})
    recs[j] = recs[j].model_copy(update={"financial_year": "FY2026"})
    return recs, "total_assets FY2026/FY2025 labels swapped (year mislabel)", ("total_assets", "FY2026")


def sign_flip(recs):
    i = _find(recs, "total_equity", "FY2025")
    recs[i] = recs[i].model_copy(update={"value": -abs(recs[i].value)})
    return recs, "total_equity FY2025 sign flipped (bracket parsed as negative)", ("total_equity", "FY2025")


def unit_error(recs):
    i = _find(recs, "total_liabilities", "FY2026")
    recs[i] = recs[i].model_copy(update={"value": recs[i].value * 100})   # lakh figure read as crore
    return recs, "total_liabilities FY2026 x100 (a lakh figure treated as crore)", ("total_liabilities", "FY2026")


CASES: dict[str, Callable] = {
    "decimal_shift": decimal_shift,
    "standalone_value_as_consolidated": standalone_value_as_consolidated,
    "standalone_record_added": standalone_record_added,
    "year_label_swap": year_label_swap,
    "sign_flip": sign_flip,
    "unit_error": unit_error,
}


def run_injection_suite(clean: list[FinancialRecord], blocks: dict) -> pd.DataFrame:
    base = validate(clean, blocks, retry=True).records_frame()
    base_bad = set(base.index[base.outcome != "accepted"])          # issues that exist in the real data
    rows = []
    for name, fn in CASES.items():
        recs, desc, (metric, fy) = fn([r.model_copy(deep=True) for r in clean])
        rep0 = validate(recs, blocks, retry=False)
        rep1 = validate(recs, blocks, retry=True)
        f0, f1 = rep0.records_frame(), rep1.records_frame()
        new0 = f0[(f0.outcome != "accepted") & (~f0.index.isin(base_bad))]
        new1 = f1[(f1.outcome != "accepted") & (~f1.index.isin(base_bad))]
        failed = sorted({c.check_id for c in rep0.checks if c.status == "fail" and c.check_id != "NARR_PBT"})
        if len(new0) == 0:
            outcome = "NOT DETECTED"
        elif len(new1) == 0:
            outcome = "recovered_from_source_by_retry"
        elif (new1.outcome == "rejected").all():
            outcome = "rejected_and_excluded"
        else:
            outcome = "left_for_review"
        rows.append({
            "injected_error": name, "description": desc,
            "detected": len(new0) > 0,
            "failed_checks": ";".join(failed) or "(record-level rule)",
            "new_records_not_accepted_no_retry": len(new0),
            "evidence": (new0.iloc[0]["reasons"][:160] if len(new0) else ""),
            "new_records_not_accepted_after_retry": len(new1),
            "final_outcome": outcome,
            "data_origin": "simulated_test",
        })
    return pd.DataFrame(rows)
