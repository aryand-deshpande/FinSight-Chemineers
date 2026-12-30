"""Task 1: number / unit / financial-year normalisation and the structured record.

Design rules
- A value that cannot be read is NEVER guessed: it becomes ``None`` (explicitly unavailable).
- Every record carries its context (scope, statement, page, section, source line, status).
- Standard money unit: INR crore.
"""
from __future__ import annotations

import math
import re
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, field_validator

STANDARD_UNIT = "INR crore"

# 1 unit of X expressed in INR crore (1 crore = 1e7 rupees)
UNIT_FACTORS_TO_CRORE = {
    "inr crore": 1.0,
    "crore": 1.0,
    "crores": 1.0,
    "cr": 1.0,
    "inr million": 0.1,
    "million": 0.1,
    "mn": 0.1,
    "inr lakh": 0.01,
    "lakh": 0.01,
    "lakhs": 0.01,
    "lac": 0.01,
    "inr thousand": 1e-4,
    "thousand": 1e-4,
    "inr billion": 100.0,
    "billion": 100.0,
    "inr": 1e-7,
    "rupees": 1e-7,
}

MISSING_MARKERS = {"", "-", "\u2013", "\u2014", "nil", "n/a", "na", "--"}


class NumberParseError(ValueError):
    """Raised when text looks like a number but cannot be read unambiguously."""


def parse_number(text: Optional[str]) -> Optional[float]:
    """Parse a number as printed in an Indian annual report.

    * ``1,505.56`` -> 1505.56         (thousands separators, also Indian 2,25,92,689 style)
    * ``(55.25)``  -> -55.25          (brackets mean negative)
    * ``-12.5`` / ``\u221212.5``      -> -12.5
    * ``-`` / ``nil`` / ``""``        -> None (explicitly missing; never silently 0)
    * ``20.65%``   -> 20.65           (percent sign dropped; caller tracks the unit)
    Anything else raises NumberParseError.
    """
    if text is None:
        return None
    s = str(text).strip().replace("\u2212", "-").replace("\u00a0", " ")
    if s.lower() in MISSING_MARKERS:
        return None
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1].strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    if s.startswith("-"):
        negative, s = (not negative), s[1:].strip()
    s = s.replace(",", "")
    if not re.fullmatch(r"\d+(\.\d+)?|\.\d+", s):
        raise NumberParseError(f"cannot parse number from {text!r}")
    value = float(s)
    return -value if negative else value


def to_inr_crore(value: Optional[float], unit: str) -> Optional[float]:
    """Convert ``value`` stated in ``unit`` to INR crore. Unknown unit -> ValueError."""
    if value is None:
        return None
    key = re.sub(r"[\u20b9`]|rs\.?", "inr ", unit.lower()).strip()
    key = re.sub(r"\s+", " ", key).replace("in ", "").strip()
    if key.startswith("inr ") and key not in UNIT_FACTORS_TO_CRORE:
        key = key[4:]
    if key not in UNIT_FACTORS_TO_CRORE:
        raise ValueError(f"unknown monetary unit {unit!r}")
    return value * UNIT_FACTORS_TO_CRORE[key]


_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}


def label_financial_year(period_text: str) -> tuple[Optional[str], bool]:
    """Return (label, ambiguous).

    Indian convention: FY2026 = year ended 31 March 2026 (April 2025 - March 2026).
    * "March 31, 2026", "31st March 2026", "FY26", "FY 2025-26", "2025-26" -> ("FY2026", False)
    * a non-March year-end ("December 31, 2025") or a bare "2026" -> flagged ambiguous
    * nothing recognisable -> (None, True)
    """
    s = period_text.strip().lower()
    m = re.search(r"fy\s*'?(\d{4})\s*[-/]\s*(\d{2,4})", s) or re.search(r"\b(\d{4})\s*[-/]\s*(\d{2})\b", s)
    if m:
        start, end = int(m.group(1)), m.group(2)
        end_year = int(end) if len(end) == 4 else (start // 100) * 100 + int(end)
        if end_year == start + 1:
            return f"FY{end_year}", False
        return None, True
    m = re.search(r"\bfy\s*'?(\d{4}|\d{2})\b", s)
    if m:
        y = int(m.group(1))
        y = y if y >= 100 else 2000 + y
        return f"FY{y}", False
    m = re.search(
        r"(?:(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+),?\s+(\d{4}))|(?:([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4}))", s)
    if m:
        month_name = m.group(2) or m.group(4)
        year = int(m.group(3) or m.group(6))
        month = _MONTHS.get(month_name)
        if month == 3:
            return f"FY{year}", False
        if month is not None:
            return f"FY{year + (1 if month >= 4 else 0)}", True   # best guess, but flagged
    m = re.fullmatch(r"\D*(\d{4})\D*", s)
    if m:
        return f"FY{m.group(1)}", True
    return None, True


Status = Literal["extracted", "unavailable", "flagged", "accepted", "rejected", "abstained"]


class FinancialRecord(BaseModel):
    """One financial value with everything needed to trace and validate it."""

    company: str
    metric: str
    value: Optional[float]
    unit: str = STANDARD_UNIT
    financial_year: str = Field(pattern=r"^FY\d{4}$")
    fy_label_ambiguous: bool = False
    scope: Literal["consolidated", "standalone"] = "consolidated"
    statement: str
    report_page: Optional[str] = None
    source_section: str
    source_line: Optional[int] = None
    note_ref: Optional[str] = None
    verification_status: Status = "extracted"
    data_origin: Literal["actual_report", "simulated_test"] = "actual_report"
    flags: list[str] = Field(default_factory=list)

    @field_validator("value")
    @classmethod
    def _finite(cls, v):
        if v is not None and not math.isfinite(v):
            raise ValueError("value must be finite or None")
        return v

    @field_validator("unit")
    @classmethod
    def _standard_unit(cls, v):
        if v not in (STANDARD_UNIT, "ratio", "percent"):
            raise ValueError(f"unit must be {STANDARD_UNIT!r} (or ratio/percent) after normalisation, got {v!r}")
        return v


def records_to_frame(records: list[FinancialRecord]) -> pd.DataFrame:
    rows = []
    for r in records:
        d = r.model_dump()
        d["flags"] = ";".join(d["flags"])
        rows.append(d)
    return pd.DataFrame(rows)


def frame_to_records(df: pd.DataFrame) -> list[FinancialRecord]:
    out = []
    for d in df.to_dict(orient="records"):
        d = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in d.items()}
        d["flags"] = [f for f in str(d.get("flags") or "").split(";") if f]
        out.append(FinancialRecord(**d))
    return out
