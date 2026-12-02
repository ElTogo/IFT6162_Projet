"""Render the 48 × 36 inch course poster from the published experiment data."""

import json
from pathlib import Path
from statistics import mean

import qrcode
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://eltogo.github.io/IFT6162_Projet/"
REPO = "https://github.com/ElTogo/IFT6162_Projet"
text = (ROOT / "website/assets/results.js").read_text(encoding="utf-8")
data = json.loads(text.removeprefix("window.projectResults = ").strip().removesuffix(";"))
metrics = data["metrics"]
labels = {"afap": "AFAP", "mpc": "Online MPC", "policy": "Learned policy"}
palette = dict(afap="#8B510C", mpc="#00766A", policy="#6546AC")
ink, muted, grid = "#142D37", "#45616A", "#DCE8E9"
peak = lambda key: mean(row["peak_reduction_kw"] for row in metrics[key])
latency = lambda key: mean(row["mean_decision_ms"] for row in metrics[key])

qr_path = ROOT / "website/assets/project-qr.png"
qrcode.make(SITE).save(qr_path)
canvas = Canvas(str(ROOT / "poster/final_poster.pdf"), pagesize=(48 * 72, 36 * 72))
canvas.setTitle("Can parked EVs shave Québec’s electricity peak?")
canvas.scale(2.4, 2.4)
H = 1080


def rect(x, top, w, h, color):
    canvas.setFillColor(HexColor(color))
    canvas.rect(x, H - top - h, w, h, fill=1, stroke=0)


def line(x, top, x2, bottom, color, width=1):
    canvas.setStrokeColor(HexColor(color))
    canvas.setLineWidth(width)
    canvas.line(x, H-top, x2, H-bottom)


def label(value, x, top, size=15, color=ink, bold=False, right=False):
    canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    canvas.setFillColor(HexColor(color))
    draw = canvas.drawRightString if right else canvas.drawString
    draw(x, H-top, str(value))


def paragraph(value, x, top, width, size=17, color=ink, bold=False):
    style = ParagraphStyle("poster", fontName="Helvetica-Bold" if bold else "Helvetica",
                           fontSize=size, leading=size * 1.27, textColor=HexColor(color))
    p = Paragraph(value, style)
    _, height = p.wrap(width, 800)
    p.drawOn(canvas, x, H - top - height)
    return top + height


def block(title, value, x, top, width):
    label(title, x, top + 25, 25, bold=True)
    return paragraph(value, x, top + 40, width) + 21


def draw_legend(x, top):
    for offset, key in zip((0, 101, 229), labels, strict=True):
        line(x + offset, top - 5, x + offset + 17, top - 5, palette[key], 3)
        label(labels[key], x + offset + 22, top, 13)


def grouped_peaks(x, top, width):
    h = 175
    left, end = x + 42, x + width - 6
    y = lambda v: top + (40-v)*h/100
    for value in (-60, -40, -20, 0, 20, 40):
        line(left, y(value), end, y(value), muted if value == 0 else grid)
        label(value, left - 6, y(value) + 4, 12, muted, right=True)
    group = (end - left) / 4
    for i, day in enumerate(("Oct 10", "Nov 13", "Dec 2", "Dec 29")):
        center = left + group * (i + .5)
        for j, key in enumerate(labels):
            value = metrics[key][i]["peak_reduction_kw"]
            rect(center+(j-1)*16-6, min(y(0), y(value)), 12, abs(y(value)-y(0)), palette[key])
        label(day, center-20, top+h+19, 12, muted)


def fleet_trace(x, top, width):
    rows = data["traces"]["2023-11-13"]
    left, end, h = x + 42, x + width - 8, 140
    selected = {key:[row for row in rows[key] if "06:00" <= row[0] <= "10:00"] for key in labels}
    vmin, vmax = -100, 100
    y = lambda v: top + (vmax-v)*h/(vmax-vmin)
    for value in (-100, -50, 0, 50, 100):
        line(left,y(value),end,y(value),muted if value == 0 else grid)
        label(value,left-6,y(value)+4,12,muted,right=True)
    for hour in range(5):
        label(f"{6+hour:02d}:00",left+(end-left)*hour/4-14,top+h+20,12,muted)
    for key, series in selected.items():
        points = [(left+i*(end-left)/(len(series)-1),y(row[3])) for i,row in enumerate(series)]
        for a,b in zip(points,points[1:]):
            line(*a,*b,palette[key],2.4)


rect(0, 0, 1440, 1080, "#F4F8F7")
rect(0, 0, 1440, 212, "#102E3E")
rect(0, 212, 1440, 7, "#35B9A4")
label("IFT6162   |   FALL 2026 FINAL PROJECT", 48, 42, 18, "#9AE5D9", True)
label("Can parked EVs shave Québec’s electricity peak?", 48, 108, 53, "#FFFFFF", True)
paragraph(f"Across four held-out workdays, online MPC lowered the mean modeled peak by "
          f"<b>{peak('mpc') - peak('afap'):.1f} kW versus fast charging</b>. The learned policy was faster "
          f"but raised the peak by {abs(peak('policy')):.2f} kW on average relative to demand without the fleet.",
          50, 134, 1255, 24, "#E3F3F1")

x, y, w = 48, 244, 378
y = block("Problem", "Workplace EVs can shift charging or export battery energy while parked. "
          "The dispatch question is whether their plug-in times and usable battery energy coincide "
          "with the provincial peak. A driver still needs enough charge to leave.",x,y,w)
y = block("Model", "We simulate 20 workplace ports on one nominal 100 kW transformer in EV2Gym. "
          "At each 15-minute step, positive power charges the connected battery and negative power "
          "exports. Arrivals and departures cluster around 08:00 and 17:00. Drivers require 70% state "
          "of charge at departure. Base load and solar affect site headroom.",x,y,w)
y = block("Controllers", "<b>AFAP</b> charges as fast as the instantaneous site filter allows. "
          "<b>Online MPC</b> minimizes the maximum forecast provincial demand plus fleet power over "
          "the remaining day. It replans every step while enforcing battery, charger, transformer "
          "and departure constraints.",x,y,w)
y = paragraph("<b>Learned policy.</b> A neural network imitates the first action of the MPC. "
          "A safety filter limits the command and MPC plans recovery when an EV is below its "
          "departure floor. Training and validation use separate dates and seeds.",x,y,w)+22
assert y < 1010

x, w = 477, 445
label("Workday peak reduction (kW)",x,269,25,bold=True)
draw_legend(x,297)
grouped_peaks(x,316,w)
paragraph("Positive values indicate peak shaving relative to Québec demand without this fleet. "
          "Online MPC shaved 27.61 kW on Nov. 13. AFAP raised the peak on three of four dates.",x,519,w,15)
label("Fleet power on Nov. 13 (kW)",x,625,25,bold=True)
draw_legend(x,653)
fleet_trace(x,670,w)
paragraph("Negative power is fleet export. Around the 07:00 provincial peak the online MPC "
          "provided net export throughout the hour. The same EVs followed different dispatches "
          "under AFAP and learned control.",x,835,w,15)

x, w = 972, 419
label("Mean decision time (ms)",x,269,25,bold=True)
for i,key in enumerate(labels):
    top=305+i*42
    label(labels[key], x, top+12, 14)
    rect(x+121,top,latency(key)*5.6,16,palette[key])
    label(f"{latency(key):.2f}",x+125+latency(key)*5.6,top+13,13)
y = paragraph("The learned policy reduced full decision latency relative to online MPC. "
          "Its timing includes filtering and occasional MPC recovery. Simulator stepping is timed separately.",
          x,437,w,15)+17
label("Closed-loop system",x,y+21,24,bold=True)
y += 36
for title,detail in [
    ("Disturbances","Arrivals · solar/base load · Québec demand"),
    ("Controller","Current state + causal forecast"),
    ("EV2Gym plant","Signed actions drive batteries and transformer"),
    ("State feedback","Battery energy · presence · site headroom"),
]:
    rect(x,y,w,42,"#E0F1EE")
    label(title,x+8,y+16,14,"#00766A",True)
    label(detail,x+8,y+34,13)
    if title != "State feedback":
        line(x+w-18,y+39,x+w-18,y+48,"#00766A",1.4)
        line(x+w-21,y+45,x+w-18,y+48,"#00766A",1.4)
        line(x+w-15,y+45,x+w-18,y+48,"#00766A",1.4)
    y+=47
label("Constraints: transformer caps and 70% departure SoC",x,y+14,13,muted)
y=block("Verification and limitations",
        "All three controllers met 80 of 80 departures with zero measured transformer violations. "
        "We checked action and SoC bounds and verified kW × hours = kWh over the 112-step episodes. "
        "The four matched tests use archived hourly demand. The site model uses an aggregate cap "
        "and omits feeder voltages. Simulated EUR tariffs and degradation are diagnostic.",
        x,y+25,w)
assert y < 1005

rect(0, 997, 1440, 83, "#102E3E")
label("Evidence: frozen seeds 120–123  ·  Hydro-Québec historical demand  ·  EV2Gym (Orfanoudakis et al., 2024)",
      48,1027,15,"#FFFFFF",True)
label("Repository: github.com/ElTogo/IFT6162_Projet",48,1054,14,"#B9E8E2")
canvas.linkURL(REPO,(47, 18, 456, 43),relative=1)
label("Interactive results",1083,1031,17,"#FFFFFF",True)
label("eltogo.github.io/IFT6162_Projet/",1083,1054,13,"#B9E8E2")
canvas.drawImage(str(qr_path),1313,H-1070,65,65)
canvas.linkURL(SITE,(1082,10,1381,76),relative=1)
canvas.showPage()
canvas.save()
