import io
import pdfplumber
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def extract_policy_text(pdf_bytes: bytes) -> str:
    """Extract selectable text from an uploaded PDF file using pdfplumber."""
    pages_text = []

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(f"--- Page {page_num} ---\n{text.strip()}")

    full_text = "\n\n".join(pages_text).strip()
    if not full_text:
        raise ValueError(
            "No readable text found in this PDF. Please upload a digital PDF or paste the policy text directly."
        )

    return full_text


def _safe_text(value: str) -> str:
    """Escape basic XML characters so ReportLab Paragraph tags never break."""
    return (
        str(value or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def generate_remediation_pdf(audit_data: dict) -> bytes:
    """Build a downloadable DPDP Remediation Report PDF from the audit JSON."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=6,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        spaceAfter=4,
    )

    story = []

    # 1. Header & Overall Score
    score = audit_data.get("compliance_score", 0)
    risk_level = _safe_text(audit_data.get("risk_level", "Moderate Risk"))
    summary = _safe_text(audit_data.get("summary", "Automated DPDP compliance summary."))

    story.append(Paragraph("DPDP Privacy Policy Compliance & Remediation Report", title_style))
    story.append(
        Paragraph(
            f"<b>Overall Compliance Score:</b> {score}% &nbsp;|&nbsp; <b>Risk Level:</b> {risk_level}",
            body_style,
        )
    )
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"<b>Executive Summary:</b> {summary}", body_style))

    # 2. Non-Compliant Clauses & Suggested Rewrites
    story.append(Paragraph("1. Non-Compliant Findings & Recommended Rewrites", section_style))
    violations = audit_data.get("non_compliant_clauses", [])

    if not violations:
        story.append(Paragraph("No major DPDP violations detected.", body_style))
    else:
        for idx, item in enumerate(violations, start=1):
            clause = _safe_text(item.get("clause_quote", "N/A"))
            issue = _safe_text(item.get("issue", "N/A"))
            citation = _safe_text(item.get("dpdp_citation", "DPDP Act 2023"))
            rewrite = _safe_text(item.get("suggested_rewrite", "N/A"))

            card_data = [
                [Paragraph(f"<b>Issue #{idx} — Citation: {citation}</b>", body_style)],
                [Paragraph(f"<b>Violation:</b> {issue}", body_style)],
                [Paragraph(f"<b>Original Text:</b> <i>\"{clause}\"</i>", body_style)],
                [Paragraph(f"<b>Compliant Rewrite:</b> {rewrite}", body_style)],
            ]
            card = Table(card_data, colWidths=[515])
            card.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEE2E2")),
                        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#FFFBFB")),
                        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#FCA5A5")),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(card)
            story.append(Spacer(1, 8))

    # 3. Compliant Clauses (Positive Findings)
    story.append(Paragraph("2. Compliant Practices (Passed Checks)", section_style))
    passed = audit_data.get("compliant_clauses", [])

    if not passed:
        story.append(Paragraph("No explicit compliant clauses highlighted.", body_style))
    else:
        for item in passed:
            point = _safe_text(item.get("requirement", ""))
            citation = _safe_text(item.get("dpdp_citation", ""))
            story.append(Paragraph(f"• <b>{point}</b> ({citation})", body_style))

    # 4. Actionable Next Steps Checklist
    story.append(Paragraph("3. Prioritized Remediation Checklist", section_style))
    checklist = audit_data.get("action_checklist", [])
    for step in checklist:
        story.append(Paragraph(f"☐ {_safe_text(step)}", body_style))

    doc.build(story)
    return buffer.getvalue()
