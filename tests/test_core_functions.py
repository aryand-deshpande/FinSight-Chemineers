"""Tests for normalisation, validation, evaluation and credit-risk code.  Run:  pytest -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.credit_risk import classify, compute_fy, z_double_prime  # noqa: E402
from src.evaluation import cohens_kappa, compare, load_gold, records_to_answers, summarise  # noqa: E402
from src.extraction import extract_all, extract_naive, extract_rating, load_blocks  # noqa: E402
from src.injection import run_injection_suite  # noqa: E402
from src.normalisation import (FinancialRecord, NumberParseError, label_financial_year,  # noqa: E402
                               parse_number, to_inr_crore)
from src.validation import validate  # noqa: E402

EXCERPTS = ROOT / "data" / "raw_or_source_data" / "dnl_ar_excerpts.txt"


@pytest.fixture(scope="module")
def blocks():
    return load_blocks(EXCERPTS)


@pytest.fixture(scope="module")
def records():
    return extract_all(EXCERPTS)


@pytest.fixture(scope="module")
def report(records, blocks):
    return validate(records, blocks)


# ---------------------------------------------------------------- normalisation
def test_parse_number_commas_and_decimals():
    assert parse_number("1,505.56") == 1505.56
    assert parse_number("2,25,92,689") == 22592689.0


def test_parse_number_brackets_are_negative():
    assert parse_number("(55.25)") == -55.25
    assert parse_number("-12.5") == -12.5
    assert parse_number("\u221212.5") == -12.5


def test_parse_number_missing_markers_are_none_not_zero():
    for marker in ("-", "", "nil", "\u2013"):
        assert parse_number(marker) is None


def test_parse_number_rejects_garbage():
    with pytest.raises(NumberParseError):
        parse_number("12.3.4")
    with pytest.raises(NumberParseError):
        parse_number("abc")


def test_unit_conversion_to_crore():
    assert to_inr_crore(250, "lakh") == pytest.approx(2.5)
    assert to_inr_crore(1000, "INR million") == pytest.approx(100.0)
    assert to_inr_crore(5, "\u20b9 in Crores") == 5
    assert to_inr_crore(None, "lakh") is None
    with pytest.raises(ValueError):
        to_inr_crore(1, "parsecs")


def test_financial_year_labelling():
    assert label_financial_year("March 31, 2026") == ("FY2026", False)
    assert label_financial_year("31st March 2025") == ("FY2025", False)
    assert label_financial_year("FY 2025-26") == ("FY2026", False)
    assert label_financial_year("2026")[1] is True                      # bare year is ambiguous
    assert label_financial_year("December 31, 2025")[1] is True         # non-March year end is flagged
    assert label_financial_year("hello") == (None, True)


def test_record_rejects_non_standard_unit_and_bad_year():
    base = dict(company="X", metric="m", value=1.0, statement="s", source_section="s")
    with pytest.raises(Exception):
        FinancialRecord(**base, financial_year="FY2026", unit="INR lakh")
    with pytest.raises(Exception):
        FinancialRecord(**base, financial_year="2026")
    with pytest.raises(Exception):
        FinancialRecord(**{**base, "value": float("inf")}, financial_year="FY2026")


# ---------------------------------------------------------------- extraction quirks
def test_extraction_handles_merged_row_and_nil_dash(records):
    d = {(r.metric, r.financial_year): r for r in records}
    assert d[("other_current_assets", "FY2026")].value == 169.38          # merged line split
    assert d[("current_tax_assets_net", "FY2025")].value is None          # '-' stays unavailable
    assert d[("current_tax_assets_net", "FY2025")].verification_status == "unavailable"


def test_extraction_uses_section_context_for_duplicate_labels(records):
    d = {(r.metric, r.financial_year): r.value for r in records}
    assert d[("nc_investments", "FY2026")] == 18.15
    assert d[("current_investments", "FY2026")] == 195.13
    assert d[("nc_borrowings", "FY2026")] == 1134.83
    assert d[("current_borrowings", "FY2026")] == 392.99


def test_extraction_handles_negative_bracket_and_control_char(records):
    d = {(r.metric, r.financial_year): r.value for r in records}
    assert d[("changes_in_inventories", "FY2026")] == -55.25


def test_records_carry_traceability(records):
    r = next(x for x in records if x.metric == "total_assets" and x.financial_year == "FY2026")
    assert r.report_page and r.source_line and r.scope == "consolidated" and r.unit == "INR crore"


def test_rating_extraction_and_missing_date(blocks):
    rating = extract_rating(blocks["credit_rating_disclosure"])
    assert (rating["agency"], rating["long_term"], rating["short_term"]) == ("ICRA", "AA", "A1+")
    assert rating["rating_date"] is None            # not stated -> explicitly unavailable, not invented


# ---------------------------------------------------------------- validation
def test_clean_data_passes_all_identities(report):
    failed = [c.check_id for c in report.checks if c.status == "fail" and c.check_id != "NARR_PBT"]
    assert failed == []


def test_balance_sheet_balances(report):
    c = {(x.check_id, x.financial_year): x for x in report.checks}
    assert c[("BS_BALANCE", "FY2026")].status == "pass"
    assert c[("EBITDA_RECON", "FY2026")].status == "pass"      # derived EBITDA reconciles to disclosed 973.09


def test_narrative_label_ambiguity_is_flagged_not_hidden(report):
    row = next(r for r in report.records if r.metric == "reported_pbt_rounded")
    assert row.verification_status == "flagged"
    # but the statement figure itself stays accepted: narrative is the weaker source
    pbt = next(r for r in report.records if r.metric == "profit_before_tax" and r.financial_year == "FY2026")
    assert pbt.verification_status == "accepted"


def test_all_injected_errors_are_detected(records, blocks):
    tbl = run_injection_suite(records, blocks)
    assert len(tbl) >= 3
    assert tbl.detected.all()
    assert (tbl.final_outcome != "NOT DETECTED").all()


def test_standalone_record_is_rejected(records, blocks):
    from src.injection import standalone_record_added
    recs, _, _ = standalone_record_added([r.model_copy(deep=True) for r in records])
    rep = validate(recs, blocks)
    assert rep.records[-1].verification_status == "rejected"


def test_missing_required_value_is_flagged_not_imputed(records, blocks):
    recs = [r.model_copy(deep=True) for r in records]
    i = next(k for k, r in enumerate(recs) if r.metric == "total_assets" and r.financial_year == "FY2026")
    recs[i] = recs[i].model_copy(update={"value": None})
    rep = validate(recs, blocks, retry=False)
    assert rep.records[i].verification_status == "flagged" and rep.records[i].value is None
    assert any(c.check_id == "COMPLETENESS" and c.status == "fail" and c.financial_year == "FY2026"
               for c in rep.checks)


# ---------------------------------------------------------------- evaluation
def test_cohens_kappa_known_values():
    assert cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    # worked by hand: po = 0.70, pe = 0.7*0.6 + 0.3*0.4 = 0.54 -> kappa = 0.16/0.46
    a = ["y"] * 25 + ["y"] * 10 + ["n"] * 5 + ["n"] * 10
    b = ["y"] * 25 + ["n"] * 10 + ["y"] * 5 + ["n"] * 10
    assert cohens_kappa(a, b) == pytest.approx(0.16 / 0.46, abs=1e-9)
    with pytest.raises(ValueError):
        cohens_kappa([1], [1, 2])


def test_gold_evaluation_metrics(report, blocks):
    gold = load_gold(str(ROOT / "data" / "gold_set.csv"))
    assert len(gold) >= 20
    s = summarise(compare(gold, records_to_answers(report.records)), "robust")
    assert s["coverage"] == 1.0 and s["silent_errors"] == 0
    naive = compare(gold, {k: (v, "no_validation") for k, v in extract_naive(blocks).items()})
    sn = summarise(naive, "naive")
    assert sn["silent_errors"] > 0 and sn["coverage"] < 1.0       # baseline shows the error classes


# ---------------------------------------------------------------- credit risk
def test_classify_zones_and_boundaries():
    assert classify(2.61) == "Safe"
    assert classify(2.6) == "Grey" and classify(1.1) == "Grey"
    assert classify(1.09) == "Distress"


def test_z_double_prime_formula():
    assert z_double_prime(1, 1, 1, 1) == pytest.approx(6.56 + 3.26 + 6.72 + 1.05)
    assert z_double_prime(0, 0, 0, 0) == 0


def test_z_score_values_for_actual_report(report):
    r26 = compute_fy(report.records, "FY2026")
    r25 = compute_fy(report.records, "FY2025")
    assert r26["Z_double_prime"] == pytest.approx(6.159, abs=1e-3)
    assert r25["Z_double_prime"] == pytest.approx(7.395, abs=1e-3)
    assert r26["zone"] == r25["zone"] == "Safe"


def test_credit_risk_abstains_when_input_not_accepted(report):
    recs = [r.model_copy(deep=True) for r in report.records]
    i = next(k for k, r in enumerate(recs) if r.metric == "retained_earnings" and r.financial_year == "FY2026")
    recs[i] = recs[i].model_copy(update={"verification_status": "flagged"})
    row = compute_fy(recs, "FY2026")
    assert row["status"] == "unavailable_abstained" and "retained_earnings" in row["reason"]
    assert "Z_double_prime" not in row
