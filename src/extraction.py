"""Extraction of statement rows from the annual-report text excerpts.

Two extractors are provided so that extraction quality can be measured (Task 3):

* ``extract_robust``  - tracks the section (non-current / current ...), handles the layout
  quirks found in this report, keeps context for every value.
* ``extract_naive``   - BASELINE written for this project: label-only lookup, no section
  context, no quirk handling. It exists to show typical silent-error classes; it is not an
  external tool.

Known layout quirks in the text layer (all seen in this report):
  Q1  two rows merged on one line:   "... 16 0.12 - (d) Other Current Assets 17 169.38 162.13"
  Q2  note number glued to the label: "...Stock-inTrade31 (55.25) (24.90)"
  Q3  same label in two sections:    "Investments", "Loans", "Borrowings", "Provisions", ...
  Q4  "-" meaning nil                 -> kept as unavailable (None), never turned into 0
  Q5  a stray control character inside a label ("Stock-in<0x02>Trade31")
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .normalisation import (
    FinancialRecord,
    NumberParseError,
    label_financial_year,
    parse_number,
    to_inr_crore,
)

COMPANY = "Deepak Nitrite Limited"

# --------------------------------------------------------------------------------------
# metric dictionaries
# --------------------------------------------------------------------------------------
BS_MAP = {
    "nca": {
        "property, plant and equipment": "ppe",
        "capital work-in-progress": "cwip",
        "goodwill": "goodwill",
        "intangible assets": "intangible_assets",
        "investments": "nc_investments",
        "loans": "nc_loans",
        "other financial assets": "nc_other_financial_assets",
        "non-current tax assets (net)": "nc_tax_assets_net",
        "deferred tax assets": "deferred_tax_assets",
        "other non-current assets": "other_nc_assets",
        "total non-current assets": "total_non_current_assets",
    },
    "ca": {
        "inventories": "inventories",
        "investments": "current_investments",
        "trade receivables": "trade_receivables",
        "cash and cash equivalents": "cash_and_equivalents",
        "bank balances other than cash and cash equivalents above": "other_bank_balances",
        "loans": "current_loans",
        "other financial assets": "current_other_financial_assets",
        "current tax assets (net)": "current_tax_assets_net",
        "other current assets": "other_current_assets",
        "total current assets": "total_current_assets",
        "total assets": "total_assets",
    },
    "eq": {
        "equity share capital": "equity_share_capital",
        "other equity": "other_equity",
        "non-controlling interest": "non_controlling_interest",
        "total equity": "total_equity",
    },
    "ncl": {
        "borrowings": "nc_borrowings",
        "lease liabilities": "nc_lease_liabilities",
        "provisions": "nc_provisions",
        "deferred tax liabilities (net)": "deferred_tax_liabilities",
        "total non-current liabilities": "total_non_current_liabilities",
    },
    "cl": {
        "borrowings": "current_borrowings",
        "lease liabilities": "current_lease_liabilities",
        "micro enterprises and small enterprises": "trade_payables_msme",
        "creditors other than micro enterprises and small enterprises": "trade_payables_other",
        "other financial liabilities": "current_other_financial_liabilities",
        "other current liabilities": "other_current_liabilities",
        "provisions": "current_provisions",
        "current tax liabilities (net)": "current_tax_liabilities_net",
        "total current liabilities": "total_current_liabilities",
        "total liabilities": "total_liabilities",
        "total equity and liabilities": "total_equity_and_liabilities",
    },
}
BS_SECTION_HEADERS = {
    "non-current assets": "nca",
    "current assets": "ca",
    "equity": "eq",
    "non-current liabilities": "ncl",
    "current liabilities": "cl",
}

PNL_MAP = {
    "revenue from operations": "revenue_from_operations",
    "other income": "other_income",
    "total income (i+ii)": "total_income",
    "cost of materials consumed": "cost_of_materials_consumed",
    "purchases of stock-in-trade": "purchases_of_stock_in_trade",
    "changes in inventories of finished goods, work-in-progress and stock-intrade": "changes_in_inventories",
    "employee benefits expense": "employee_benefits_expense",
    "power & fuel expenses": "power_and_fuel_expenses",
    "finance costs": "finance_costs",
    "depreciation and amortisation expense": "depreciation_and_amortisation",
    "other expenses": "other_expenses",
    "total expenses (iv)": "total_expenses",
    "profit before exceptional items and tax (iii-iv)": "pbt_before_exceptional",
    "exceptional items": "exceptional_items",
    "profit before tax (v-vi)": "profit_before_tax",
    "current tax": "current_tax",
    "deferred tax": "deferred_tax",
    "profit for the year (vii-viii)": "profit_for_the_year",
}

NOTE19_MAP = {
    "retained earnings": "retained_earnings",
    "general reserve": "general_reserve",
    "capital reserve": "capital_reserve",
    "capital redemption reserve": "capital_redemption_reserve",
    "securities premium": "securities_premium",
    "equity instruments through other comprehensive income": "oci_equity_instruments_reserve",
    "foreign currency translation reserve": "fx_translation_reserve",
    "total": "other_equity_note19_total",
}

RATIO_MAP = {
    "ebitda (excluding other income & exceptional item)": "reported_ebitda_excl_oi_exceptional",
    "finance cost (excluding interest on lease)": "finance_cost_excl_lease_interest",
    "interest coverage ratio": "reported_interest_coverage_ratio",
}

NUM = r"\(?-?[\d,]+\.\d+\)?|-"
ROW_RE = re.compile(rf"^(?P<label>.+?)\s+(?:(?P<note>\d{{1,2}})\s+)?(?P<v1>{NUM})\s+(?P<v2>{NUM})\s*$")
PREFIX_RE = re.compile(r"^(?:\(?[a-z]\)|[ivx]+\.)\s+", re.I)
CTRL_RE = re.compile(r"[\x00-\x1f]")
GLUED_NOTE_RE = re.compile(r"^(?P<label>.*[A-Za-z])(?P<note>\d{1,2})$")


@dataclass
class Block:
    meta: dict
    lines: list[str] = field(default_factory=list)


def parse_excerpt_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    cur: Optional[Block] = None
    for line in text.splitlines():
        if line.startswith("## BLOCK "):
            meta = dict(kv.split("=", 1) for kv in line[len("## BLOCK "):].split(" | "))
            cur = Block(meta=meta)
        elif line.startswith("## END"):
            if cur:
                blocks.append(cur)
            cur = None
        elif cur is not None:
            cur.lines.append(line)
    return blocks


def load_blocks(path: str | Path) -> dict[str, Block]:
    return {b.meta["id"]: b for b in parse_excerpt_blocks(Path(path).read_text(encoding="utf-8"))}


def _norm_label(label: str) -> str:
    s = CTRL_RE.sub("", label)          # Q5: stray control characters inside words (e.g. 'Stock-in\x02Trade')
    s = PREFIX_RE.sub("", s.strip())
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _first_line(meta: dict) -> int:
    return int(meta["source_lines"].split("-")[0])


def _make_record(block: Block, metric: str, v: Optional[float], fy: str, ambiguous: bool,
                 note: Optional[str], line_no: int, flags: list[str], section: str) -> FinancialRecord:
    status = "unavailable" if v is None else "extracted"
    unit = "ratio" if metric.endswith("ratio") else "percent" if metric.endswith("_pct") else "INR crore"
    return FinancialRecord(
        unit=unit,
        company=COMPANY,
        metric=metric,
        value=to_inr_crore(v, "INR crore") if unit == "INR crore" else v,
        financial_year=fy,
        fy_label_ambiguous=ambiguous,
        scope=block.meta["scope"] if block.meta["scope"] in ("consolidated", "standalone") else "consolidated",
        statement=block.meta["statement"],
        report_page=block.meta.get("printed_page_inferred"),
        source_section=section,
        source_line=line_no,
        note_ref=note,
        verification_status=status,
        flags=flags,
    )


def _column_years(block: Block) -> list[tuple[str, bool]]:
    """Read the two period headings, e.g. 'March 31, 2026' then 'March 31, 2025'."""
    pat = r"(March|December|June|September)\s+\d{1,2},\s*\d{4}"
    heads: list[str] = []
    for ln in block.lines[:14]:            # title line repeats the current year: keep distinct dates only
        m = re.search(pat, ln)
        if m and m.group(0) not in heads:
            heads.append(m.group(0))
    years = [label_financial_year(h) for h in heads[:2]]
    if len(years) < 2 or any(y[0] is None for y in years):
        raise ValueError(f"cannot read two period headings in block {block.meta['id']}")
    return [(y[0], y[1]) for y in years]


# --------------------------------------------------------------------------------------
# robust extractor
# --------------------------------------------------------------------------------------
def _split_merged(line: str) -> list[str]:
    """Q1: split '... 0.12 - (d) Other ...' into two rows."""
    parts = re.sub(r"(\s-)\s+(\([a-z]\)\s)", r"\1\n\2", line).split("\n")
    return parts


def extract_robust(block: Block) -> list[FinancialRecord]:
    (fy1, amb1), (fy2, amb2) = _column_years(block)
    sid = block.meta["id"]
    base = _first_line(block.meta)
    recs: list[FinancialRecord] = []
    section = None
    for off, raw in enumerate(block.lines):
        line_no = base + off
        stripped = raw.strip()
        if sid == "consolidated_balance_sheet" and stripped.lower() in BS_SECTION_HEADERS:
            section = BS_SECTION_HEADERS[stripped.lower()]
            continue
        for piece in _split_merged(stripped):
            piece = piece.strip()
            flags: list[str] = []
            if piece != stripped:
                flags.append("merged_line_split")
            m = ROW_RE.match(piece)
            if not m:
                continue
            label, note = m.group("label"), m.group("note")
            if CTRL_RE.search(label):
                flags.append("control_char_in_label")
                label = CTRL_RE.sub("", label)
            g = GLUED_NOTE_RE.match(label)
            if g and note is None and not label.rstrip().endswith(")"):
                label, note = g.group("label"), g.group("note")
                flags.append("note_glued_to_label")
            nlabel = _norm_label(label)
            if sid == "consolidated_balance_sheet":
                metric = BS_MAP.get(section or "", {}).get(nlabel)
            elif sid == "consolidated_pnl":
                metric = PNL_MAP.get(nlabel)
            elif sid == "consolidated_note19_other_equity":
                metric = NOTE19_MAP.get(nlabel)
            elif sid in ("consolidated_ratio_disclosure", "standalone_ratio_disclosure"):
                metric = RATIO_MAP.get(nlabel)
            else:
                metric = None
            if metric is None:
                continue
            for raw_v, fy, amb in ((m.group("v1"), fy1, amb1), (m.group("v2"), fy2, amb2)):
                try:
                    v = parse_number(raw_v)
                except NumberParseError:
                    v = None
                f = list(flags)
                if v is None:
                    f.append("dash_nil_marker")
                recs.append(_make_record(block, metric, v, fy, amb, note, line_no, f, section or sid))
    return recs


def extract_narrative(block: Block) -> list[FinancialRecord]:
    """Reported (rounded) EBITDA / margin / PBT / PAT from the MD&A sentence, FY2026 only."""
    text = " ".join(block.lines)
    base = _first_line(block.meta)
    out = []
    spec = {
        "reported_ebitda_rounded": r"EBITDA of\s*\u20b9\s*([\d,]+)\s*Crores",
        "reported_ebitda_margin_pct": r"margin of approximately\s*([\d.]+)%",
        "reported_pbt_rounded": r"Profit Before Tax\s*stood at\s*\u20b9\s*([\d,]+)\s*Crores",
        "reported_pat_rounded": r"Profit After Tax for the year was\s*\u20b9\s*([\d,]+)\s*Crores",
    }
    for metric, pat in spec.items():
        m = re.search(pat, text)
        v = parse_number(m.group(1)) if m else None
        out.append(_make_record(block, metric, v, "FY2026", False, None, base,
                                ["rounded_in_narrative"] + ([] if m else ["not_found"]), "MD&A narrative"))
    return out


def extract_rating(block: Block) -> dict:
    text = " ".join(block.lines)
    lt = re.search(r"Long Term Rating:\s*\[(\w+)\](\w+)\s*\(.*?\)\s*\((\w+)\)", text)
    st = re.search(r"Short Term Rating:\s*\[(\w+)\]([\w+]+)", text)
    return {
        "agency": lt.group(1) if lt else None,
        "long_term": lt.group(2) if lt else None,
        "outlook": lt.group(3) if lt else None,
        "short_term": st.group(2) if st else None,
        "report_page": block.meta.get("printed_page_inferred"),
        "source_line": _first_line(block.meta),
        "rating_date": None,       # not stated in the extracted text -> explicitly unavailable
    }


def extract_all(excerpt_path: str | Path, include_standalone: bool = False) -> list[FinancialRecord]:
    blocks = load_blocks(excerpt_path)
    recs: list[FinancialRecord] = []
    for bid in ("consolidated_balance_sheet", "consolidated_pnl", "consolidated_note19_other_equity",
                "consolidated_ratio_disclosure"):
        recs += extract_robust(blocks[bid])
    recs += extract_narrative(blocks["narrative_mdna"])
    if include_standalone:
        recs += extract_robust(blocks["standalone_ratio_disclosure"])
    return recs


# --------------------------------------------------------------------------------------
# naive baseline extractor (label-only; written to expose silent-error classes)
# --------------------------------------------------------------------------------------
NAIVE_ROW = re.compile(r"^(?P<label>.+?)\s+(?:\d{1,2}\s+)?(?P<v1>[\d,]+\.\d+|\([\d,]+\.\d+\))\s+(?P<v2>[\d,]+\.\d+|\([\d,]+\.\d+\))\s*$")


def _flat_label_map() -> dict[str, str]:
    """One metric per label, first definition wins (the usual developer shortcut)."""
    flat: dict[str, str] = {}
    for sec in BS_MAP.values():
        for k, v in sec.items():
            flat.setdefault(k, v)
    for k, v in PNL_MAP.items():
        flat.setdefault(k, v)
    for k, v in NOTE19_MAP.items():
        flat.setdefault(k, v)
    for k, v in RATIO_MAP.items():
        flat.setdefault(k, v)
    return flat


def extract_naive(blocks: dict[str, Block]) -> dict[tuple[str, str], Optional[float]]:
    """Return {(metric, FYxxxx): value}. Later rows silently overwrite earlier ones."""
    flat = _flat_label_map()
    out: dict[tuple[str, str], Optional[float]] = {}
    for bid in ("consolidated_balance_sheet", "consolidated_pnl", "consolidated_note19_other_equity",
                "consolidated_ratio_disclosure"):
        b = blocks[bid]
        (fy1, _), (fy2, _) = _column_years(b)
        for raw in b.lines:
            m = NAIVE_ROW.match(raw.strip())
            if not m:
                continue
            metric = flat.get(_norm_label(m.group("label")))
            if metric is None:
                continue
            out[(metric, fy1)] = parse_number(m.group("v1"))
            out[(metric, fy2)] = parse_number(m.group("v2"))
    return out
