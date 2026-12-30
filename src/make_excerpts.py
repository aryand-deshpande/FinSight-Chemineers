"""Build data/raw_or_source_data/dnl_ar_excerpts.txt from the full annual-report text file.

Only the blocks needed for this project are copied (verbatim). Each block records the line
range in the source text file and the *printed* page number inferred from the page footer
that follows the block. The page number is INFERRED from the text layer and must be checked
against the PDF (see README, limitations).

Usage:  python src/make_excerpts.py <AR_text_file> [output_file]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# (block_id, first_line, last_line, statement, scope, description)  -- 1-based, inclusive
BLOCKS = [
    ("consolidated_balance_sheet", 25832, 25894, "balance_sheet", "consolidated", "Consolidated Balance Sheet"),
    ("consolidated_pnl", 25924, 25951, "profit_and_loss", "consolidated", "Consolidated Statement of Profit and Loss (to PAT)"),
    ("consolidated_note19_other_equity", 27272, 27288, "note_19_other_equity", "consolidated", "Consolidated Note 19 Other Equity"),
    ("consolidated_ratio_disclosure", 28096, 28105, "ratio_disclosure", "consolidated", "Consolidated Note 41 Interest Coverage Ratio table"),
    ("standalone_ratio_disclosure", 24818, 24827, "ratio_disclosure", "standalone", "Standalone Interest Coverage Ratio table"),
    ("narrative_mdna", 3877, 3880, "narrative", "consolidated", "Narrative: reported EBITDA and margin"),
    ("credit_rating_disclosure", 21588, 21592, "credit_rating", "company", "Credit ratings for bank loan facilities"),
]

FOOTER = re.compile(r"DEEPAK NITRITE LIMITED|CORPORATE OVERVIEW\s+\d+\s+STATUTORY REPORTS")


def printed_page(lines: list[str], first_line: int) -> str | None:
    """First page-footer number at or after `first_line` (1-based)."""
    for i in range(first_line - 1, min(len(lines), first_line + 400)):
        if FOOTER.search(lines[i]):
            for j in range(i + 1, min(i + 3, len(lines))):
                if lines[j].strip().isdigit():
                    return lines[j].strip()
    return None


def main(src: str, out: str) -> None:
    lines = Path(src).read_text(encoding="utf-8", errors="replace").splitlines()
    parts = []
    for block_id, a, b, stmt, scope, desc in BLOCKS:
        page = printed_page(lines, a)
        parts.append(
            f"## BLOCK id={block_id} | source_lines={a}-{b} | printed_page_inferred={page} | "
            f"statement={stmt} | scope={scope} | desc={desc}"
        )
        parts.extend(lines[a - 1 : b])
        parts.append("## END")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "data/raw_or_source_data/dnl_ar_excerpts.txt"
    main(src, out)
