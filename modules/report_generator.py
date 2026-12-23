from datetime import datetime
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


class ReportGenerator:
    """Generates clean, university-ready PDF grading reports without merging distinct submissions."""

    def _grade_label(self, percentage):
        if percentage >= 85:
            return "A (Excellent)"
        if percentage >= 75:
            return "B+ (Very Good)"
        if percentage >= 65:
            return "B (Good)"
        if percentage >= 50:
            return "C (Satisfactory)"
        if percentage >= 40:
            return "D (Pass)"
        return "F (Needs Work)"

    def _normalize_entries(self, results, total_possible=0):
        entries = []
        grouped_legacy = {}

        for idx, item in enumerate(results):
            if isinstance(item, dict):
                obtained = float(item.get("total_obtained", item.get("obtained_marks", 0.0)))
                possible = float(item.get("total_possible", total_possible or 0.0))
                similarity = item.get("average_similarity")
                if similarity is None and possible > 0:
                    similarity = round((obtained / possible) * 100.0, 2)
                entries.append({
                    "student_name": item.get("student_name") or "Unknown Student",
                    "enrollment": item.get("registration_number") or item.get("enrollment") or "N/A",
                    "file_name": item.get("file_name") or "-",
                    "similarity": round(float(similarity or 0.0), 1),
                    "obtained_marks": round(obtained, 2),
                    "total_marks": round(possible, 2),
                })
            else:
                # Legacy tuple support: (id, student_name, enrollment, question, sim, nlp, ml, final_marks, ...)
                student_name = item[1] or "Unknown Student"
                enrollment = item[2] or "N/A"
                question = item[3]
                similarity = float(item[4] or 0.0) if len(item) > 4 and item[4] is not None else None
                final_marks = float(item[7] or 0.0)

                if question is None:
                    # Pre-aggregated row from dashboard
                    pct_sim = similarity if similarity is not None else (
                        (final_marks / float(total_possible) * 100.0) if total_possible else 0.0
                    )
                    entries.append({
                        "student_name": student_name,
                        "enrollment": enrollment,
                        "file_name": "-",
                        "similarity": round(pct_sim, 1),
                        "obtained_marks": round(final_marks, 2),
                        "total_marks": round(float(total_possible or 0.0), 2),
                    })
                else:
                    key = (student_name, enrollment)
                    if key not in grouped_legacy:
                        grouped_legacy[key] = {
                            "student_name": student_name,
                            "enrollment": enrollment,
                            "file_name": "-",
                            "sims": [],
                            "obtained_marks": 0.0,
                            "total_marks": round(float(total_possible or 0.0), 2),
                        }
                    grouped_legacy[key]["obtained_marks"] += final_marks
                    if similarity is not None:
                        grouped_legacy[key]["sims"].append(similarity)

        for g in grouped_legacy.values():
            avg_sim = sum(g["sims"]) / len(g["sims"]) if g["sims"] else 0.0
            entries.append({
                "student_name": g["student_name"],
                "enrollment": g["enrollment"],
                "file_name": g["file_name"],
                "similarity": round(avg_sim, 1),
                "obtained_marks": round(g["obtained_marks"], 2),
                "total_marks": g["total_marks"],
            })

        return entries

    def generate_report(self, results, output_path, total_possible=0, assignment_title="Assignment Evaluation", subject=""):
        entries = self._normalize_entries(results, total_possible=total_possible)

        document = SimpleDocTemplate(
            output_path,
            pagesize=landscape(A4),
            leftMargin=28,
            rightMargin=28,
            topMargin=28,
            bottomMargin=28,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=18,
            textColor=colors.HexColor("#1E3A8A"),
            spaceAfter=6,
        )
        subtitle_style = ParagraphStyle(
            "ReportSubTitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#475569"),
            alignment=1,
            spaceAfter=14,
        )
        cell_style = ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontSize=9,
            leading=11,
            textColor=colors.HexColor("#0F172A"),
        )
        center_cell_style = ParagraphStyle(
            "TableCellCenter",
            parent=cell_style,
            alignment=1,
        )

        elements = []
        elements.append(Paragraph("AI Assignment Grading Report", title_style))

        meta_parts = [f"<b>Assignment:</b> {escape(str(assignment_title))}"]
        if subject:
            meta_parts.append(f"<b>Course:</b> {escape(str(subject))}")
        meta_parts.append(f"<b>Generated:</b> {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
        meta_parts.append(f"<b>Total Graded:</b> {len(entries)}")
        if entries:
            avg_marks = sum(e["obtained_marks"] for e in entries) / len(entries)
            max_tot = entries[0]["total_marks"]
            meta_parts.append(f"<b>Class Average:</b> {avg_marks:.2f}" + (f" / {max_tot:g}" if max_tot else ""))

        elements.append(Paragraph(" &nbsp;|&nbsp; ".join(meta_parts), subtitle_style))
        elements.append(Spacer(1, 8))

        table_data = [[
            "#",
            "Student Name",
            "Enrollment No.",
            "Source File",
            "Closeness",
            "Obtained",
            "Total",
            "Percentage",
            "Assessment",
        ]]

        for idx, student in enumerate(entries, start=1):
            tot = student["total_marks"]
            obt = student["obtained_marks"]
            pct = round((obt / tot) * 100.0, 1) if tot > 0 else round(student["similarity"], 1)
            table_data.append([
                Paragraph(str(idx), center_cell_style),
                Paragraph(escape(str(student["student_name"])), cell_style),
                Paragraph(escape(str(student["enrollment"])), center_cell_style),
                Paragraph(escape(str(student["file_name"])), cell_style),
                Paragraph(f"{student['similarity']:.1f}%", center_cell_style),
                Paragraph(f"<b>{obt:.2f}</b>", center_cell_style),
                Paragraph(f"{tot:g}" if tot > 0 else "-", center_cell_style),
                Paragraph(f"{pct:.1f}%", center_cell_style),
                Paragraph(escape(self._grade_label(pct)), center_cell_style),
            ])

        if len(table_data) == 1:
            table_data.append(["-", "No records available", "-", "-", "-", "-", "-", "-", "-"])

        table = Table(
            table_data,
            colWidths=[28, 155, 105, 145, 68, 65, 55, 72, 92],
            repeatRows=1,
        )

        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9.5),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]

        for row_idx in range(1, len(table_data)):
            bg = colors.HexColor("#F8FAFC") if row_idx % 2 == 0 else colors.white
            style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), bg))

        table.setStyle(TableStyle(style_cmds))
        elements.append(table)
        document.build(elements)
