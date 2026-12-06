from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.config import REPORTS_DIR


logger = logging.getLogger(__name__)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _md_inline_to_rml(text: str) -> str:
    """
    Convert basic inline Markdown (**bold**, *italic*, `code`, URLs) into
    ReportLab Paragraph XML markup safely, leaving no raw Markdown markers.
    """
    escaped = escape(text)

    # Convert [label](url) links
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s\)]+)\)",
        r'<link href="\2" color="#1d4ed8"><u>\1</u></link>',
        escaped,
    )

    # Convert bare URLs
    escaped = re.sub(
        r"(?<!href=\")(?<!href=')(https?://[^\s<>\]\)]+)",
        r'<link href="\1" color="#1d4ed8"><u>\1</u></link>',
        escaped,
    )

    # Bold **...**
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    # Italic *...*
    escaped = re.sub(r"(?<!\*)\*([^\*]+?)\*(?!\*)", r"<i>\1</i>", escaped)
    # Inline code `...`
    escaped = re.sub(r"`([^`]+?)`", r'<font name="Courier">\1</font>', escaped)

    return escaped


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_kicker": ParagraphStyle(
            "CoverKicker",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#374151"),
            spaceAfter=6,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=28,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#111827"),
            spaceAfter=12,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            textColor=colors.HexColor("#4b5563"),
            spaceAfter=18,
        ),
        "meta_label": ParagraphStyle(
            "MetaLabel",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#111827"),
        ),
        "meta_val": ParagraphStyle(
            "MetaVal",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#374151"),
        ),
        "h1": ParagraphStyle(
            "ARDAH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=20,
            textColor=colors.HexColor("#111827"),
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "ARDAH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=17,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=11,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "ARDAH3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#374151"),
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "ARDABody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14.5,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#1f2937"),
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "ARDABullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.8,
            leading=14,
            leftIndent=14,
            firstLineIndent=-8,
            textColor=colors.HexColor("#1f2937"),
            spaceAfter=3.5,
        ),
        "reference": ParagraphStyle(
            "ARDAReference",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=12.5,
            leftIndent=16,
            firstLineIndent=-16,
            textColor=colors.HexColor("#1f2937"),
            spaceAfter=4.5,
        ),
        "table_header": ParagraphStyle(
            "ARDATableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=11,
            textColor=colors.white,
        ),
        "table_cell": ParagraphStyle(
            "ARDATableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=10.8,
            textColor=colors.HexColor("#1f2937"),
        ),
        "disclaimer": ParagraphStyle(
            "ARDADisclaimer",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.8,
            leading=12.5,
            textColor=colors.HexColor("#4b5563"),
            spaceBefore=6,
            spaceAfter=6,
        ),
    }


def _parse_markdown_table(
    lines: list[str],
    styles: dict[str, ParagraphStyle],
    avail_width: float,
) -> Table | None:
    """Parse a Markdown pipe-table into a wrapped ReportLab Table."""
    rows: list[list[str]] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r"[-:\s]+", c or "-") for c in cells):
            continue
        rows.append(cells)

    if len(rows) < 2:
        return None

    col_count = max(len(r) for r in rows)
    norm_rows: list[list[Paragraph]] = []
    for r_idx, r in enumerate(rows):
        padded = r + [""] * (col_count - len(r))
        style = styles["table_header"] if r_idx == 0 else styles["table_cell"]
        norm_rows.append([Paragraph(_md_inline_to_rml(c), style) for c in padded[:col_count]])

    col_widths = [avail_width / col_count] * col_count
    tbl = Table(norm_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def generate_academic_pdf(
    state: dict[str, Any],
    report_markdown: str,
    *,
    filename: str | None = None,
) -> Path:
    """
    Render the ARDA research report into a clean, print-ready A4 academic PDF.
    Returns the Path to the generated PDF file.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = _clean(state.get("run_id")) or "arda_run"
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", run_id).strip("_") or "arda_report"
    pdf_name = filename or f"{safe_name}_report.pdf"
    if not pdf_name.lower().endswith(".pdf"):
        pdf_name += ".pdf"
    pdf_path = REPORTS_DIR / pdf_name

    styles = _build_styles()
    margin = 20 * mm
    avail_width = A4[0] - 2 * margin
    generated_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    topic = _clean(state.get("research_query")) or "Autonomous Research Report"

    def _draw_page_chrome(canvas: Any, doc: Any) -> None:
        page_num = canvas.getPageNumber()
        if page_num == 1:
            return
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(
            margin,
            A4[1] - 13 * mm,
            f"ARDA Research Report  |  {topic[:65]}",
        )
        canvas.drawRightString(
            A4[0] - margin,
            A4[1] - 13 * mm,
            f"Run ID: {run_id}",
        )
        canvas.setStrokeColor(colors.HexColor("#e5e7eb"))
        canvas.line(margin, A4[1] - 15 * mm, A4[0] - margin, A4[1] - 15 * mm)
        canvas.line(margin, 14 * mm, A4[0] - margin, 14 * mm)
        canvas.drawString(margin, 9.5 * mm, f"Generated: {generated_date}")
        canvas.drawRightString(A4[0] - margin, 9.5 * mm, f"Page {page_num}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=f"ARDA Research Report - {topic}",
        author="ARDA - Autonomous Research & Development Agent",
    )

    story: list[Any] = []

    # ------------------------------------------------------------
    # TITLE PAGE
    # ------------------------------------------------------------
    story.append(Spacer(1, 22 * mm))
    story.append(Paragraph("ARDA — AUTONOMOUS RESEARCH &amp; DEVELOPMENT AGENT", styles["cover_kicker"]))
    story.append(Paragraph(escape(topic), styles["cover_title"]))
    story.append(
        Paragraph(
            "Evidence-Driven Autonomous Literature Synthesis, Gap Discovery, Candidate Ranking &amp; Validation Report",
            styles["cover_sub"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#111827"), spaceAfter=14))

    meta_rows = [
        ["Research Topic", topic],
        ["Domain", _clean(state.get("domain")) or "General Research"],
        ["Objective", _clean(state.get("objective")) or "Comprehensive autonomous investigation"],
        ["Timeline", _clean(state.get("timeline")) or "All available years"],
        ["Regional Focus", _clean(state.get("regional_focus")) or "India"],
        ["Research Mode", (_clean(state.get("research_mode")) or "deep").title()],
        ["Generated Date", generated_date],
        ["Research Run ID", run_id],
    ]
    meta_table_data = [
        [
            Paragraph(escape(k), styles["meta_label"]),
            Paragraph(escape(v), styles["meta_val"]),
        ]
        for k, v in meta_rows
    ]
    meta_tbl = Table(meta_table_data, colWidths=[45 * mm, avail_width - 45 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f9fafb")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e7eb")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 16 * mm))

    retrieval_stats = state.get("retrieval_stats") or {}
    if retrieval_stats:
        story.append(
            Paragraph(
                escape(
                    f"Corpus Summary: {retrieval_stats.get('discovered_count', 0)} candidate papers discovered, "
                    f"{retrieval_stats.get('unique_count', 0)} unique works, "
                    f"{len(state.get('literature_papers') or [])} selected into the central citation registry."
                ),
                styles["meta_val"],
            )
        )
        story.append(Spacer(1, 8 * mm))

    story.append(
        Paragraph(
            "Academic Research Notice: This report was autonomously compiled by ARDA from retrieved scholarly "
            "literature (OpenAlex, arXiv, Semantic Scholar, Crossref) and synthesized using Gemini. "
            "All citations correspond to retrieved metadata; missing DOIs or regional evidence are explicitly disclosed.",
            styles["disclaimer"],
        )
    )
    story.append(PageBreak())

    # ------------------------------------------------------------
    # BODY (MARKDOWN -> CLEAN ACADEMIC FLOWABLES)
    # ------------------------------------------------------------
    lines = (report_markdown or "").splitlines()
    i = 0
    in_references = False
    in_code_block = False

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if stripped.startswith("```"):
            in_code_block = not in_code_block
            i += 1
            continue

        if in_code_block:
            if stripped:
                story.append(Paragraph(f'<font name="Courier" size="8.5">{escape(raw)}</font>', styles["body"]))
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        if stripped in {"---", "***", "___"}:
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#e5e7eb"), spaceBefore=4, spaceAfter=6))
            i += 1
            continue

        # Markdown pipe table
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            tbl = _parse_markdown_table(tbl_lines, styles, avail_width)
            if tbl is not None:
                story.append(Spacer(1, 3))
                story.append(tbl)
                story.append(Spacer(1, 7))
            continue

        # Headings
        if stripped.startswith("# "):
            heading_text = stripped[2:].strip()
            in_references = heading_text.lower().startswith("references")
            if heading_text.lower().startswith(("references", "appendix")):
                story.append(PageBreak())
            story.append(Paragraph(_md_inline_to_rml(heading_text), styles["h1"]))
            i += 1
            continue

        if stripped.startswith("## "):
            heading_text = stripped[3:].strip()
            in_references = heading_text.lower().startswith("references")
            if heading_text.lower().startswith(("references", "appendix")):
                story.append(PageBreak())
            story.append(Paragraph(_md_inline_to_rml(heading_text), styles["h1"]))
            i += 1
            continue

        if stripped.startswith("### "):
            story.append(Paragraph(_md_inline_to_rml(stripped[4:].strip()), styles["h2"]))
            i += 1
            continue

        if stripped.startswith("#### "):
            story.append(Paragraph(_md_inline_to_rml(stripped[5:].strip()), styles["h3"]))
            i += 1
            continue

        # Bullet / numbered list
        if re.match(r"^[-*•]\s+", stripped):
            item_text = re.sub(r"^[-*•]\s+", "", stripped)
            story.append(Paragraph("• " + _md_inline_to_rml(item_text), styles["bullet"]))
            i += 1
            continue

        if re.match(r"^\d+\.\s+", stripped):
            story.append(Paragraph(_md_inline_to_rml(stripped), styles["bullet"]))
            i += 1
            continue

        # Reference entries [1] ...
        if in_references or re.match(r"^\[\d+\]\s+", stripped):
            story.append(Paragraph(_md_inline_to_rml(stripped), styles["reference"]))
            i += 1
            continue

        # Regular paragraph (merge consecutive non-blank lines)
        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "|", "```", "---", "***"))
                or re.match(r"^[-*•]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^\[\d+\]\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        story.append(Paragraph(_md_inline_to_rml(" ".join(para_lines)), styles["body"]))

    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    return pdf_path
