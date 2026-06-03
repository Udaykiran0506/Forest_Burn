from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

from reportlab.lib import colors

import os
from datetime import datetime


def generate_report(

    filename,

    burn_area,

    affected_area,

    confidence,

    risk_level,

    status,

    original_image,

    mask_image,

    overlay_image,

    boundary_image

):

    os.makedirs(
        "reports",
        exist_ok=True
    )

    pdf_path = (
        f"reports/{filename}_report.pdf"
    )

    doc = SimpleDocTemplate(
        pdf_path
    )

    styles = (
        getSampleStyleSheet()
    )

    elements = []

    # ==================================
    # TITLE
    # ==================================

    title = Paragraph(

        "Forest Burn Detection Report",

        styles["Title"]

    )

    elements.append(title)

    elements.append(
        Spacer(1, 12)
    )

    # ==================================
    # TIMESTAMP
    # ==================================

    timestamp = Paragraph(

        f"Generated On: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",

        styles["Normal"]

    )

    elements.append(
        timestamp
    )

    elements.append(
        Spacer(1, 12)
    )

    # ==================================
    # DETAILS
    # ==================================

    details = f"""
    <b>Filename:</b> {filename}<br/>
    <b>Burn Area:</b> {burn_area}%<br/>
    <b>Affected Area:</b> {affected_area} Hectares<br/>
    <b>Confidence:</b> {confidence}%<br/>
    <b>Risk Level:</b> {risk_level}<br/>
    <b>Status:</b> {status}<br/>
    <b>Model:</b> Swin Transformer + DINOv2<br/>
    <b>Satellite:</b> HLS<br/>
    <b>Resolution:</b> 30m<br/>
    """

    elements.append(
        Paragraph(
            details,
            styles["BodyText"]
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # ==================================
    # ORIGINAL
    # ==================================

    elements.append(
        Paragraph(
            "Original Image",
            styles["Heading2"]
        )
    )

    elements.append(
        Image(
            original_image,
            width=300,
            height=220
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # ==================================
    # MASK
    # ==================================

    elements.append(
        Paragraph(
            "Predicted Burn Mask",
            styles["Heading2"]
        )
    )

    elements.append(
        Image(
            mask_image,
            width=300,
            height=220
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # ==================================
    # OVERLAY
    # ==================================

    elements.append(
        Paragraph(
            "Burn Overlay",
            styles["Heading2"]
        )
    )

    elements.append(
        Image(
            overlay_image,
            width=300,
            height=220
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # ==================================
    # BOUNDARY
    # ==================================

    elements.append(
        Paragraph(
            "Boundary Overlay",
            styles["Heading2"]
        )
    )

    elements.append(
        Image(
            boundary_image,
            width=300,
            height=220
        )
    )

    elements.append(
        Spacer(1, 20)
    )

    # ==================================
    # FOOTER
    # ==================================

    footer = Paragraph(

        "Generated using Swin Transformer + DINOv2 Burn Detection Model",

        styles["Italic"]

    )

    elements.append(
        footer
    )

    doc.build(
        elements
    )

    return pdf_path