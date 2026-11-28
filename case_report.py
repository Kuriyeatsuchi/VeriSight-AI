"""Render a printable, one-page report from a live research case trace."""

from io import BytesIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from workstation_ui import ACTIONS, FEATURE_TESTS, ROOT, STRESS_TESTS

INK = HexColor("#152835")
MUTED = HexColor("#47616F")
LINE = HexColor("#CBD9E1")


def make_case_report(trace):
    output = BytesIO()
    page = canvas.Canvas(output, pagesize=letter)
    page.setTitle(f"VeriSight AI research case {trace['case']}")
    width, height = letter
    margin = 43

    def text(label, x, y, size=10, *, bold=False, color=INK):
        page.setFillColor(color)
        page.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        page.drawString(x, y, label)

    def rule(y):
        page.setStrokeColor(LINE)
        page.line(margin, y, width - margin, y)

    page.setFillColor(HexColor("#142735"))
    page.rect(0, height - 120, width, 120, fill=1, stroke=0)
    text("VERISIGHT AI", margin, height - 38, 10, bold=True, color=HexColor("#70D7CE"))
    text("Research case report", margin, height - 72, 28, bold=True, color=HexColor("#FFFFFF"))
    text("Predict  /  Challenge  /  Correct", margin, height - 96, 11, color=HexColor("#CBD9E1"))

    page.setFillColor(HexColor("#F8EBCF"))
    page.roundRect(margin, 625, width - 2 * margin, 28, 5, fill=1, stroke=0)
    text("Research use only. Random, untrained weights. No patient-care decisions.", margin + 11, 635, 10, bold=True)

    text(f"TBX11K / {trace['case']}", margin, 595, 16, bold=True)
    category = trace["provenance"]["category"]
    text(f"Dataset category: {category}", margin, 574, color=MUTED)
    text("Project split: primary training", margin, 557, color=MUTED)
    stress = STRESS_TESTS[trace["pixel_stress"]][0]
    text(f"Pixel stress: {stress}", margin, 540, color=MUTED)

    image_size = 174
    image_x = width - margin - image_size
    page.drawImage(str(ROOT / "assets" / "tbx11k" / f"{trace['case']}.png"), image_x, 423, image_size, image_size)
    text("Source radiograph", image_x, 409, 9, color=MUTED)

    text("Untrained intervention scores", margin, 512, 12, bold=True)
    for index, (key, score) in enumerate(trace["intervention_scores"].items()):
        y = 490 - 23 * index
        text(FEATURE_TESTS[key][0], margin, y)
        text(f"{score:.3%}", margin + 174, y, bold=True)

    rule(382)
    text("Recovery policy", margin, 354, 16, bold=True)
    routing = trace["routing"]
    text(f"Selected action: {ACTIONS[routing['selected']][0]}", margin, 332, 11, bold=True)
    text(f"Miss cost: {routing['miss_cost']}x  |  Minimum utility to switch: {routing['gate']:.2f}", margin, 312, color=MUTED)
    for index, (key, utility) in enumerate(routing["utilities"].items()):
        y = 287 - 23 * index
        text(ACTIONS[key][0], margin, y)
        text(f"{utility:+.3f}", margin + 230, y, bold=True)

    rule(213)
    text("Interpretation", margin, 186, 13, bold=True)
    text("The scores illustrate feature interventions and routing with seed-42 random weights.", margin, 166)
    text("Reported study results appear separately in the Research Dashboard.", margin, 149)

    rule(101)
    text("Image credit: TBX11K, Liu et al., Media Computing Lab, Nankai University (CC BY 4.0).", margin, 78, 9, color=MUTED)
    text("Dataset and publication  |  mmcheng.net/tb/", margin, 59, 9, color=MUTED)
    page.linkURL("https://mmcheng.net/tb/", (margin, 56, margin + 190, 69), relative=0)
    page.showPage()
    page.save()
    return output.getvalue()
