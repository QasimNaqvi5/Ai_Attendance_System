"""
PDF Generator for Attendance Reports
Uses ReportLab to create styled PDFs
"""

from datetime import date
import io


def generate_student_pdf(student, records) -> bytes:
    """
    Generate a styled PDF attendance report for a student.
    Returns bytes of the PDF.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    except ImportError:
        raise ImportError("reportlab is required. Run: pip install reportlab")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                            rightMargin=1.5*cm, leftMargin=1.5*cm,
                            topMargin=1.5*cm, bottomMargin=1.5*cm)

    # Colors
    primary = colors.HexColor('#1a1a2e')
    accent = colors.HexColor('#4f8ef7')
    light_blue = colors.HexColor('#e8f0fe')
    green = colors.HexColor('#22c55e')
    red = colors.HexColor('#ef4444')
    orange = colors.HexColor('#f59e0b')
    white = colors.white
    light_gray = colors.HexColor('#f8fafc')
    mid_gray = colors.HexColor('#94a3b8')

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle('Title', parent=styles['Normal'],
        fontSize=22, fontName='Helvetica-Bold',
        textColor=primary, alignment=TA_CENTER, spaceAfter=4)

    subtitle_style = ParagraphStyle('Subtitle', parent=styles['Normal'],
        fontSize=11, fontName='Helvetica',
        textColor=mid_gray, alignment=TA_CENTER, spaceAfter=16)

    label_style = ParagraphStyle('Label', parent=styles['Normal'],
        fontSize=9, fontName='Helvetica-Bold',
        textColor=mid_gray, spaceAfter=2)

    value_style = ParagraphStyle('Value', parent=styles['Normal'],
        fontSize=12, fontName='Helvetica-Bold',
        textColor=primary, spaceAfter=12)

    section_style = ParagraphStyle('Section', parent=styles['Normal'],
        fontSize=13, fontName='Helvetica-Bold',
        textColor=primary, spaceBefore=12, spaceAfter=6)

    story = []

    # Header
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("🎓 AI Smart Attendance System", title_style))
    story.append(Paragraph("Official Attendance Report", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=accent, spaceAfter=16))

    # Student Info Card
    total = len(records)
    present = sum(1 for r in records if r.status == 'Present')
    absent = total - present
    pct = round((present / total) * 100, 1) if total > 0 else 0

    info_data = [
        ['Student Name', student.name, 'Roll Number', student.roll_number],
        ['Department', student.department or 'N/A', 'Section', student.section or 'N/A'],
        ['Email', student.email, 'Report Date', date.today().strftime('%B %d, %Y')],
    ]
    info_table = Table(info_data, colWidths=[3.5*cm, 6.5*cm, 3.5*cm, 4.5*cm])
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), light_gray),
        ('BACKGROUND', (0, 0), (0, -1), light_blue),
        ('BACKGROUND', (2, 0), (2, -1), light_blue),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('TEXTCOLOR', (0, 0), (0, -1), accent),
        ('TEXTCOLOR', (2, 0), (2, -1), accent),
        ('TEXTCOLOR', (1, 0), (1, -1), primary),
        ('TEXTCOLOR', (3, 0), (3, -1), primary),
        ('PADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('ROWBACKGROUNDS', (0, 0), (-1, -1), [light_gray, white]),
        ('ROUNDEDCORNERS', [4]),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 0.6*cm))

    # Summary Stats
    story.append(Paragraph("Attendance Summary", section_style))
    pct_color = green if pct >= 75 else (orange if pct >= 60 else red)
    status_text = "✅ Good Standing" if pct >= 75 else ("⚠️ Warning" if pct >= 60 else "❌ Critical")

    stats_data = [
        ['Total Classes', 'Classes Attended', 'Classes Absent', 'Attendance %', 'Status'],
        [str(total), str(present), str(absent), f'{pct}%', status_text],
    ]
    stats_table = Table(stats_data, colWidths=[3.5*cm, 4*cm, 3.5*cm, 3.5*cm, 3.5*cm])
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 10),
        ('BACKGROUND', (0, 1), (-1, 1), light_blue),
        ('TEXTCOLOR', (3, 1), (3, 1), pct_color),
        ('TEXTCOLOR', (4, 1), (4, 1), pct_color),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
    ]))
    story.append(stats_table)
    story.append(Spacer(1, 0.6*cm))

    # Attendance Records Table
    if records:
        story.append(Paragraph("Detailed Attendance Records", section_style))
        table_data = [['#', 'Date', 'Day', 'Time In', 'Subject', 'Status']]
        for i, r in enumerate(records, 1):
            day = r.date.strftime('%A')
            time_str = r.time_in.strftime('%I:%M %p') if r.time_in else '-'
            status = r.status
            table_data.append([str(i), str(r.date), day, time_str, r.subject or 'General', status])

        col_widths = [1*cm, 3*cm, 3*cm, 3*cm, 4.5*cm, 3.5*cm]
        records_table = Table(table_data, colWidths=col_widths, repeatRows=1)

        style_cmds = [
            ('BACKGROUND', (0, 0), (-1, 0), primary),
            ('TEXTCOLOR', (0, 0), (-1, 0), white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8.5),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING', (0, 0), (-1, -1), 7),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, light_gray]),
        ]
        # Color status cells
        for i, row in enumerate(table_data[1:], 1):
            status = row[5]
            if status == 'Present':
                style_cmds.append(('TEXTCOLOR', (5, i), (5, i), green))
                style_cmds.append(('FONTNAME', (5, i), (5, i), 'Helvetica-Bold'))
            elif status == 'Absent':
                style_cmds.append(('TEXTCOLOR', (5, i), (5, i), red))
                style_cmds.append(('FONTNAME', (5, i), (5, i), 'Helvetica-Bold'))
            else:
                style_cmds.append(('TEXTCOLOR', (5, i), (5, i), orange))

        records_table.setStyle(TableStyle(style_cmds))
        story.append(records_table)

    # Footer
    story.append(Spacer(1, 0.8*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=mid_gray))
    story.append(Spacer(1, 0.2*cm))
    footer_style = ParagraphStyle('Footer', parent=styles['Normal'],
        fontSize=8, textColor=mid_gray, alignment=TA_CENTER)
    story.append(Paragraph(
        f"Generated by AI Smart Attendance System • {date.today().strftime('%B %d, %Y')} • Confidential",
        footer_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
