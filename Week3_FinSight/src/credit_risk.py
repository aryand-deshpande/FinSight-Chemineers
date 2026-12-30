"""Task 5: Altman Z'' credit-risk screening.

    X1 = (Current assets - Current liabilities) / Total assets
    X2 = Retained earnings / Total assets
    X3 = EBIT / Total assets
    X4 = Book value of equity / Total liabilities
    Z'' = 6.56*X1 + 3.26*X2 + 6.72*X3 + 1.05*X4          (as given in the assignment brief, no constant)
    Zones: Safe > 2.6 ; Grey 1.1 - 2.6 ; Distress < 1.1

Only records whose validation outcome is 'accepted' are used. If any input is missing or not accepted,
the score is NOT computed (abstention) and the reason is stated.

Documented choices (primary variant):
  * EBIT   = profit before exceptional items and tax + finance costs   (exceptional items excluded;
             other income kept, as it is part of the reported profit)
  * Equity = total equity including non-controlling interest (consolidated book value)
Sensitivity variants change one choice at a time.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from .normalisation import FinancialRecord

COEFFS = (6.56, 3.26, 6.72, 1.05)
SAFE_ABOVE = 2.6
DISTRESS_BELOW = 1.1

INPUT_METRICS = [
    "total_current_assets", "total_current_liabilities", "total_assets", "retained_earnings",
    "pbt_before_exceptional", "profit_before_tax", "finance_costs", "total_equity",
    "non_controlling_interest", "total_liabilities",
]

VARIANTS = {
    "primary": {"ebit": "pre_exceptional", "equity": "total_incl_nci"},
    "ebit_after_exceptional": {"ebit": "post_exceptional", "equity": "total_incl_nci"},
    "equity_excl_nci": {"ebit": "pre_exceptional", "equity": "excl_nci"},
}


def classify(z: float) -> str:
    if z > SAFE_ABOVE:
        return "Safe"
    if z < DISTRESS_BELOW:
        return "Distress"
    return "Grey"


def z_double_prime(x1: float, x2: float, x3: float, x4: float) -> float:
    return COEFFS[0] * x1 + COEFFS[1] * x2 + COEFFS[2] * x3 + COEFFS[3] * x4


def _inputs(records: list[FinancialRecord], fy: str) -> tuple[dict, list[str], dict]:
    vals, problems, pages = {}, [], {}
    for m in INPUT_METRICS:
        hits = [r for r in records if r.metric == m and r.financial_year == fy and r.scope == "consolidated"]
        if not hits:
            problems.append(f"{m}: not found")
            continue
        r = hits[-1]
        pages[m] = r.report_page
        if r.verification_status != "accepted" or r.value is None:
            problems.append(f"{m}: not accepted ({r.verification_status})")
            continue
        vals[m] = r.value
    return vals, problems, pages


def compute_fy(records: list[FinancialRecord], fy: str, variant: str = "primary") -> dict:
    spec = VARIANTS[variant]
    vals, problems, pages = _inputs(records, fy)
    row = {"financial_year": fy, "variant": variant, "ebit_definition": spec["ebit"],
           "equity_definition": spec["equity"], "scope": "consolidated", "unit": "INR crore"}
    ebit_needs = ["pbt_before_exceptional", "finance_costs"] if spec["ebit"] == "pre_exceptional" else ["profit_before_tax", "finance_costs"]
    eq_needs = ["total_equity"] + (["non_controlling_interest"] if spec["equity"] == "excl_nci" else [])
    need = ["total_current_assets", "total_current_liabilities", "total_assets", "retained_earnings",
            "total_liabilities"] + ebit_needs + eq_needs
    missing = [p for p in problems if p.split(":")[0] in need]
    if missing:
        row.update({"status": "unavailable_abstained", "reason": "; ".join(missing)})
        return row
    ta = vals["total_assets"]
    ebit = (vals["pbt_before_exceptional"] if spec["ebit"] == "pre_exceptional" else vals["profit_before_tax"]) + vals["finance_costs"]
    equity = vals["total_equity"] - (vals["non_controlling_interest"] if spec["equity"] == "excl_nci" else 0.0)
    x1 = (vals["total_current_assets"] - vals["total_current_liabilities"]) / ta
    x2 = vals["retained_earnings"] / ta
    x3 = ebit / ta
    x4 = equity / vals["total_liabilities"]
    z = z_double_prime(x1, x2, x3, x4)
    row.update({
        "status": "computed", "reason": "",
        "working_capital": vals["total_current_assets"] - vals["total_current_liabilities"],
        "retained_earnings": vals["retained_earnings"], "ebit": ebit, "book_equity": equity,
        "total_assets": ta, "total_liabilities": vals["total_liabilities"],
        "X1": x1, "X2": x2, "X3": x3, "X4": x4,
        "term1": COEFFS[0] * x1, "term2": COEFFS[1] * x2, "term3": COEFFS[2] * x3, "term4": COEFFS[3] * x4,
        "Z_double_prime": z, "zone": classify(z),
        "input_pages_inferred": ",".join(sorted({str(p) for p in pages.values() if p})),
    })
    return row


def credit_risk_table(records: list[FinancialRecord], rating: Optional[dict] = None,
                      years: tuple[str, ...] = ("FY2025", "FY2026")) -> pd.DataFrame:
    rows = []
    for variant in VARIANTS:
        for fy in years:
            r = compute_fy(records, fy, variant)
            if rating:
                r.update({
                    "published_rating_agency": rating.get("agency"),
                    "published_long_term_rating": f"[{rating.get('agency')}]{rating.get('long_term')} ({rating.get('outlook')})",
                    "published_short_term_rating": f"[{rating.get('agency')}]{rating.get('short_term')}",
                    "rating_source": f"Annual report p.{rating.get('report_page')} (printed, inferred), source line {rating.get('source_line')}",
                    "rating_date": rating.get("rating_date") or "unavailable (not stated in the extracted text)",
                })
            rows.append(r)
    return pd.DataFrame(rows)


def interpret(table: pd.DataFrame) -> str:
    """Short, factual interpretation of the primary-variant movement."""
    p = table[(table.variant == "primary") & (table.status == "computed")].set_index("financial_year")
    if not {"FY2025", "FY2026"} <= set(p.index):
        return "Score not available for both years; no movement can be described."
    a, b = p.loc["FY2025"], p.loc["FY2026"]
    drivers = {k: b[k] - a[k] for k in ("term1", "term2", "term3", "term4")}
    names = {"term1": "working capital / assets (X1)", "term2": "retained earnings / assets (X2)",
             "term3": "EBIT / assets (X3)", "term4": "equity / liabilities (X4)"}
    biggest = max(drivers, key=lambda k: abs(drivers[k]))
    return (f"Z'' moved from {a['Z_double_prime']:.2f} ({a['zone']}) in FY2025 to {b['Z_double_prime']:.2f} "
            f"({b['zone']}) in FY2026. The largest change came from {names[biggest]} "
            f"({drivers[biggest]:+.2f} points).")
