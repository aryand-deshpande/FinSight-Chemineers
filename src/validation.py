"""Task 2: validation layer - completeness, accounting identities, scope/year/unit checks,
derived-ratio reconciliation, outcome per record, and a documented retry / review / abstain path.

Outcome per record:  accepted | flagged | rejected
Resolution column:   "" | retry_succeeded | review_required | abstained_unavailable
Downstream rule: credit_risk.py only uses records whose outcome is 'accepted'.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd

from .extraction import extract_robust
from .normalisation import FinancialRecord

EXPECTED_COMPANY = "Deepak Nitrite Limited"
EXPECTED_YEARS = ("FY2026", "FY2025")
EXPECTED_SCOPE = "consolidated"

REQUIRED_METRICS = [
    "total_assets", "total_current_assets", "total_current_liabilities", "total_liabilities",
    "total_equity", "other_equity", "retained_earnings", "revenue_from_operations",
    "finance_costs", "depreciation_and_amortisation", "pbt_before_exceptional",
    "profit_before_tax", "profit_for_the_year",
]
NON_NEGATIVE = {
    "total_assets", "total_current_assets", "total_current_liabilities", "total_liabilities",
    "total_equity", "equity_share_capital", "revenue_from_operations", "finance_costs",
    "depreciation_and_amortisation", "ppe", "inventories", "trade_receivables",
    "total_non_current_assets", "total_non_current_liabilities",
}

TOL = 0.05          # INR crore; statements are printed to 2 decimals and add up many lines


class _Missing(Exception):
    pass


@dataclass
class CheckResult:
    check_id: str
    financial_year: str
    status: str                 # pass | fail | skipped
    lhs: Optional[float]
    rhs: Optional[float]
    diff: Optional[float]
    tolerance: float
    metrics: list[str]
    description: str


# (id, description, lhs_fn, rhs_fn, metrics, tolerance) - lhs/rhs take getters (g strict, g0 nil-as-zero)
def _sum0(g0, names):
    return sum(g0(n) for n in names)


IDENTITIES: list[tuple[str, str, Callable, Callable, list[str], float]] = [
    ("BS_BALANCE", "Total assets = total equity + total liabilities",
     lambda g, g0: g("total_assets"), lambda g, g0: g("total_equity") + g("total_liabilities"),
     ["total_assets", "total_equity", "total_liabilities"], TOL),
    ("BS_ASSET_SPLIT", "Total assets = non-current + current assets",
     lambda g, g0: g("total_assets"), lambda g, g0: g("total_non_current_assets") + g("total_current_assets"),
     ["total_assets", "total_non_current_assets", "total_current_assets"], TOL),
    ("BS_LIAB_SPLIT", "Total liabilities = non-current + current liabilities",
     lambda g, g0: g("total_liabilities"),
     lambda g, g0: g("total_non_current_liabilities") + g("total_current_liabilities"),
     ["total_liabilities", "total_non_current_liabilities", "total_current_liabilities"], TOL),
    ("BS_EQL_TOTAL", "Total equity and liabilities = total assets",
     lambda g, g0: g("total_equity_and_liabilities"), lambda g, g0: g("total_assets"),
     ["total_equity_and_liabilities", "total_assets"], TOL),
    ("NET_WORTH", "Total equity = share capital + other equity + non-controlling interest",
     lambda g, g0: g("total_equity"),
     lambda g, g0: g("equity_share_capital") + g("other_equity") + g("non_controlling_interest"),
     ["total_equity", "equity_share_capital", "other_equity", "non_controlling_interest"], TOL),
    ("NOTE19_TIES_BS", "Other equity (balance sheet) = Note 19 total",
     lambda g, g0: g("other_equity"), lambda g, g0: g("other_equity_note19_total"),
     ["other_equity", "other_equity_note19_total"], TOL),
    ("NOTE19_SUM", "Note 19 components add up to the Note 19 total",
     lambda g, g0: g("other_equity_note19_total"),
     lambda g, g0: _sum0(g0, ["retained_earnings", "general_reserve", "capital_reserve",
                            "capital_redemption_reserve", "securities_premium",
                            "oci_equity_instruments_reserve", "fx_translation_reserve"]),
     ["other_equity_note19_total", "retained_earnings", "general_reserve", "capital_reserve",
      "capital_redemption_reserve", "securities_premium", "oci_equity_instruments_reserve",
      "fx_translation_reserve"], TOL),
    ("CA_SUM", "Current-asset lines add up to total current assets (dash = nil)",
     lambda g, g0: g("total_current_assets"),
     lambda g, g0: _sum0(g0, ["inventories", "current_investments", "trade_receivables", "cash_and_equivalents",
                            "other_bank_balances", "current_loans", "current_other_financial_assets",
                            "current_tax_assets_net", "other_current_assets"]),
     ["total_current_assets", "inventories", "current_investments", "trade_receivables",
      "cash_and_equivalents", "other_bank_balances", "current_loans", "current_other_financial_assets",
      "current_tax_assets_net", "other_current_assets"], TOL),
    ("NCA_SUM", "Non-current-asset lines add up to total non-current assets",
     lambda g, g0: g("total_non_current_assets"),
     lambda g, g0: _sum0(g0, ["ppe", "cwip", "goodwill", "intangible_assets", "nc_investments", "nc_loans",
                            "nc_other_financial_assets", "nc_tax_assets_net", "deferred_tax_assets",
                            "other_nc_assets"]),
     ["total_non_current_assets", "ppe", "cwip", "goodwill", "intangible_assets", "nc_investments",
      "nc_loans", "nc_other_financial_assets", "nc_tax_assets_net", "deferred_tax_assets", "other_nc_assets"], TOL),
    ("CL_SUM", "Current-liability lines add up to total current liabilities",
     lambda g, g0: g("total_current_liabilities"),
     lambda g, g0: _sum0(g0, ["current_borrowings", "current_lease_liabilities", "trade_payables_msme",
                            "trade_payables_other", "current_other_financial_liabilities",
                            "other_current_liabilities", "current_provisions", "current_tax_liabilities_net"]),
     ["total_current_liabilities", "current_borrowings", "current_lease_liabilities", "trade_payables_msme",
      "trade_payables_other", "current_other_financial_liabilities", "other_current_liabilities",
      "current_provisions", "current_tax_liabilities_net"], TOL),
    ("NCL_SUM", "Non-current-liability lines add up to total non-current liabilities",
     lambda g, g0: g("total_non_current_liabilities"),
     lambda g, g0: _sum0(g0, ["nc_borrowings", "nc_lease_liabilities", "nc_provisions", "deferred_tax_liabilities"]),
     ["total_non_current_liabilities", "nc_borrowings", "nc_lease_liabilities", "nc_provisions",
      "deferred_tax_liabilities"], TOL),
    ("PNL_TOTAL_INCOME", "Total income = revenue from operations + other income",
     lambda g, g0: g("total_income"), lambda g, g0: g("revenue_from_operations") + g("other_income"),
     ["total_income", "revenue_from_operations", "other_income"], TOL),
    ("PNL_EXPENSES_SUM", "Expense lines add up to total expenses",
     lambda g, g0: g("total_expenses"),
     lambda g, g0: _sum0(g0, ["cost_of_materials_consumed", "purchases_of_stock_in_trade",
                            "changes_in_inventories", "employee_benefits_expense", "power_and_fuel_expenses",
                            "finance_costs", "depreciation_and_amortisation", "other_expenses"]),
     ["total_expenses", "cost_of_materials_consumed", "purchases_of_stock_in_trade", "changes_in_inventories",
      "employee_benefits_expense", "power_and_fuel_expenses", "finance_costs",
      "depreciation_and_amortisation", "other_expenses"], TOL),
    ("PNL_PBT_BEFORE_EXC", "PBT before exceptional items = total income - total expenses",
     lambda g, g0: g("pbt_before_exceptional"), lambda g, g0: g("total_income") - g("total_expenses"),
     ["pbt_before_exceptional", "total_income", "total_expenses"], TOL),
    ("PNL_PBT", "PBT = PBT before exceptional items - exceptional items (dash = nil)",
     lambda g, g0: g("profit_before_tax"), lambda g, g0: g("pbt_before_exceptional") - g0("exceptional_items"),
     ["profit_before_tax", "pbt_before_exceptional", "exceptional_items"], TOL),
    ("PNL_PAT", "PAT = PBT - current tax - deferred tax",
     lambda g, g0: g("profit_for_the_year"),
     lambda g, g0: g("profit_before_tax") - g("current_tax") - g("deferred_tax"),
     ["profit_for_the_year", "profit_before_tax", "current_tax", "deferred_tax"], TOL),
    # EBIT / EBITDA relationships and reconciliation to the company's own disclosure
    ("EBITDA_RECON", "EBITDA (excl. other income & exceptional) derived from the P&L, less lease interest, "
                     "= EBITDA disclosed in the ratio note",
     lambda g, g0: g("pbt_before_exceptional") + g("finance_costs") + g("depreciation_and_amortisation")
                   - g("other_income") - (g("finance_costs") - g("finance_cost_excl_lease_interest")),
     lambda g, g0: g("reported_ebitda_excl_oi_exceptional"),
     ["pbt_before_exceptional", "finance_costs", "depreciation_and_amortisation", "other_income",
      "finance_cost_excl_lease_interest", "reported_ebitda_excl_oi_exceptional"], TOL),
    ("ICR_RECON", "Reported interest coverage ratio = reported EBITDA / finance cost excl. lease interest",
     lambda g, g0: g("reported_interest_coverage_ratio"),
     lambda g, g0: g("reported_ebitda_excl_oi_exceptional") / g("finance_cost_excl_lease_interest"),
     ["reported_interest_coverage_ratio", "reported_ebitda_excl_oi_exceptional",
      "finance_cost_excl_lease_interest"], 0.01),
]

# narrative (rounded) values, FY2026 only: (check_id, description, narrative metric, derived fn, tolerance)
ROUNDED_CHECKS = [
    ("NARR_EBITDA", "Narrative EBITDA (rounded) = PBT before exceptional + finance costs + D&A",
     "reported_ebitda_rounded",
     lambda g, g0: g("pbt_before_exceptional") + g("finance_costs") + g("depreciation_and_amortisation"), 0.5,
     ["reported_ebitda_rounded", "pbt_before_exceptional", "finance_costs", "depreciation_and_amortisation"]),
    ("NARR_EBITDA_MARGIN", "Narrative EBITDA margin (%) = derived EBITDA / total income",
     "reported_ebitda_margin_pct",
     lambda g, g0: 100 * (g("pbt_before_exceptional") + g("finance_costs") + g("depreciation_and_amortisation"))
                   / g("total_income"), 0.05,
     ["reported_ebitda_margin_pct", "pbt_before_exceptional", "finance_costs",
      "depreciation_and_amortisation", "total_income"]),
    ("NARR_PBT", "Narrative 'Profit Before Tax' (rounded) = statutory profit before tax",
     "reported_pbt_rounded", lambda g, g0: g("profit_before_tax"), 0.5,
     ["reported_pbt_rounded", "profit_before_tax"]),
    ("NARR_PAT", "Narrative PAT (rounded) = profit for the year",
     "reported_pat_rounded", lambda g, g0: g("profit_for_the_year"), 0.5,
     ["reported_pat_rounded", "profit_for_the_year"]),
]


@dataclass
class ValidationReport:
    records: list[FinancialRecord]
    checks: list[CheckResult]
    reasons: dict[int, list[str]] = field(default_factory=dict)
    resolution: dict[int, str] = field(default_factory=dict)

    def records_frame(self) -> pd.DataFrame:
        rows = []
        for i, r in enumerate(self.records):
            rows.append({
                "company": r.company, "metric": r.metric, "financial_year": r.financial_year,
                "scope": r.scope, "value_inr_crore": r.value, "unit": r.unit,
                "report_page_inferred": r.report_page, "source_line": r.source_line,
                "data_origin": r.data_origin,
                "outcome": r.verification_status if r.verification_status in ("accepted", "flagged", "rejected") else "flagged",
                "resolution": self.resolution.get(i, ""),
                "reasons": " | ".join(self.reasons.get(i, [])),
                "extraction_flags": ";".join(r.flags),
            })
        return pd.DataFrame(rows)

    def checks_frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.__dict__ | {"metrics": ";".join(c.metrics)} for c in self.checks])


def _blamed(c: CheckResult) -> list[str]:
    """Narrative (rounded) checks blame only the narrative figure; statement values are authoritative."""
    return c.metrics[:1] if c.check_id.startswith("NARR_") else c.metrics


def _index(records: list[FinancialRecord]) -> dict[tuple[str, str], int]:
    """(metric, FY) -> index of the consolidated, usable record (last wins; scope must match)."""
    idx: dict[tuple[str, str], int] = {}
    for i, r in enumerate(records):
        if r.scope == EXPECTED_SCOPE and r.company == EXPECTED_COMPANY:
            idx[(r.metric, r.financial_year)] = i
    return idx


def run_checks(records: list[FinancialRecord]) -> list[CheckResult]:
    idx = _index(records)
    out: list[CheckResult] = []
    for fy in EXPECTED_YEARS:
        def g(name, _fy=fy):
            i = idx.get((name, _fy))
            if i is None or records[i].value is None:
                raise _Missing(name)
            return records[i].value

        def g0(name, _fy=fy):
            i = idx.get((name, _fy))
            if i is None:
                raise _Missing(name)
            return records[i].value or 0.0

        for cid, desc, lhs_fn, rhs_fn, metrics, tol in IDENTITIES:
            try:
                lhs, rhs = lhs_fn(g, g0), rhs_fn(g, g0)
                diff = lhs - rhs
                out.append(CheckResult(cid, fy, "pass" if abs(diff) <= tol else "fail", lhs, rhs, diff, tol, metrics, desc))
            except _Missing:
                out.append(CheckResult(cid, fy, "skipped", None, None, None, tol, metrics, desc + " [inputs unavailable]"))
        if fy == "FY2026":
            for cid, desc, nm, derived, tol, metrics in ROUNDED_CHECKS:
                try:
                    lhs, rhs = g(nm), derived(g, g0)
                    diff = lhs - rhs
                    out.append(CheckResult(cid, fy, "pass" if abs(diff) <= tol else "fail", lhs, rhs, diff, tol, metrics, desc))
                except _Missing:
                    out.append(CheckResult(cid, fy, "skipped", None, None, None, tol, metrics, desc + " [inputs unavailable]"))
        # completeness of key fields
        missing = [m for m in REQUIRED_METRICS if (m, fy) not in idx or records[idx[(m, fy)]].value is None]
        out.append(CheckResult("COMPLETENESS", fy, "pass" if not missing else "fail",
                               float(len(REQUIRED_METRICS) - len(missing)), float(len(REQUIRED_METRICS)),
                               float(-len(missing)), 0.0, missing,
                               "All required key fields present: " + (", ".join(missing) or "yes")))
    return out


def validate(records: list[FinancialRecord], blocks: Optional[dict] = None,
             retry: bool = True) -> ValidationReport:
    """Validate, optionally retry failed checks by re-extracting from the source block, return report.

    Retry policy (documented): for a failed identity, re-extract its input metrics from the original
    source block with the robust parser. If values change and the identity then passes, the corrected
    values are used (resolution=retry_succeeded). If it still fails, the involved records stay
    flagged (resolution=review_required) and are not used downstream.
    """
    records = [r.model_copy(deep=True) for r in records]
    reasons: dict[int, list[str]] = {}
    resolution: dict[int, str] = {}

    def note(i: int, text: str):
        reasons.setdefault(i, []).append(text)

    def apply(checks: list[CheckResult], recs: list[FinancialRecord]) -> set[int]:
        flagged: set[int] = set()
        idx = _index(recs)
        for c in checks:
            if c.status == "fail":
                for m in _blamed(c):
                    i = idx.get((m, c.financial_year))
                    if i is not None:
                        flagged.add(i)
        return flagged

    checks = run_checks(records)
    failed = [c for c in checks if c.status == "fail" and c.check_id != "COMPLETENESS"]

    # ---- retry from source --------------------------------------------------------------
    if retry and blocks and failed:
        fresh: dict[tuple[str, str], FinancialRecord] = {}
        for bid in ("consolidated_balance_sheet", "consolidated_pnl", "consolidated_note19_other_equity",
                    "consolidated_ratio_disclosure"):
            for fr in extract_robust(blocks[bid]):
                fresh[(fr.metric, fr.financial_year)] = fr
        for c in failed:
            idx = _index(records)
            replaced = []
            for m in c.metrics:
                i = idx.get((m, c.financial_year))
                fr = fresh.get((m, c.financial_year))
                if i is not None and fr is not None and fr.value != records[i].value:
                    replaced.append((i, records[i].value, fr.value))
                    records[i] = records[i].model_copy(update={"value": fr.value, "flags": records[i].flags + ["retry_reextracted"]})
            if replaced:
                again = [x for x in run_checks(records) if x.check_id == c.check_id and x.financial_year == c.financial_year][0]
                for i, old, new in replaced:
                    note(i, f"retry: {c.check_id} failed with value {old}; re-extracted {new} from source")
                    resolution[i] = "retry_succeeded" if again.status == "pass" else "review_required"
        checks_after = run_checks(records)
    else:
        checks_after = checks

    # ---- record-level hard rules (evaluated on the final values, after any retry) ----------
    hard_rejected: set[int] = set()
    for i, r in enumerate(records):
        if r.company != EXPECTED_COMPANY:
            hard_rejected.add(i); note(i, f"company mismatch: {r.company!r}")
        if r.scope != EXPECTED_SCOPE:
            hard_rejected.add(i); note(i, f"scope mismatch: {r.scope} value, project uses {EXPECTED_SCOPE}")
        if r.financial_year not in EXPECTED_YEARS:
            hard_rejected.add(i); note(i, f"financial year {r.financial_year} not in {EXPECTED_YEARS}")
        if r.value is not None and r.metric in NON_NEGATIVE and r.value < 0:
            hard_rejected.add(i); note(i, "implausible sign: negative value for a non-negative metric")
        if r.data_origin != "actual_report":
            hard_rejected.add(i); note(i, "simulated data must not enter the actual-report dataset")

    flagged_ids = apply(checks_after, records)
    for c in checks_after:
        if c.status == "fail":
            idx = _index(records)
            for m in _blamed(c):
                i = idx.get((m, c.financial_year))
                if i is not None:
                    note(i, f"{c.check_id} failed (diff {c.diff:.4f} > tol {c.tolerance}): {c.description}"
                         if c.diff is not None else f"{c.check_id}: {c.description}")
                    resolution.setdefault(i, "review_required")

    # ---- final outcome per record ---------------------------------------------------------
    for i, r in enumerate(records):
        required = r.metric in REQUIRED_METRICS
        if i in hard_rejected:
            outcome = "rejected"
        elif r.value is None:
            outcome = "flagged" if required else "accepted"
            note(i, "value unavailable (reported as '-' / not found); not imputed")
            resolution[i] = "abstained_unavailable"
        elif i in flagged_ids:
            outcome = "flagged"
        elif r.fy_label_ambiguous:
            outcome = "flagged"; note(i, "financial-year label ambiguous")
        else:
            outcome = "accepted"
        if r.metric == "reported_pbt_rounded" and outcome == "flagged":
            note(i, "label ambiguity: narrative 'Profit Before Tax' equals PBT BEFORE exceptional items "
                    "(769.93), not statutory PBT (757.09)")
        records[i] = records[i].model_copy(update={"verification_status": outcome})

    return ValidationReport(records=records, checks=checks_after, reasons=reasons, resolution=resolution)
