#!/usr/bin/env python3
"""
Generate Publication-Grade Microsoft Word (.docx) Version of ROSE5770 Section 3 Report.

Produces:
  section3_system_design/Section3_System_Design_and_Methodology.docx

Features:
  - A4 Hong Kong academic layout (2.2 cm margins, Times New Roman, 1.15 spacing, justified)
  - Clean native Word bold/italic/subscript/superscript math formatting (zero raw LaTeX)
  - Styled Tables (Table 3.1 & Table 3.2) with navy headers, zebra rows, cell padding, cantSplit
  - All 10 high-resolution self-created figures (Figures 3.1-3.10) embedded at full readable
    width with keep_with_next so captions never detach across page breaks
  - APA 6th hanging-indent References + subtle running page-number footer
"""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x33, 0x41, 0x55)
BODY_COLOR = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)

NAVY_HEX = "1B365D"
ZEBRA_HEX = "F4F7FA"
BORDER_HEX = "CBD5E1"


def set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=70, bottom=70, left=105, right=105):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_hex: str = BORDER_HEX):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_run_styled(p, text: str, bold=False, italic=False, sub=False, sup=False,
                   font_name="Times New Roman", size_pt=10.5, color=BODY_COLOR):
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.subscript = sub
    r.font.superscript = sup
    r.font.name = font_name
    r.font.size = Pt(size_pt)
    if color is not None:
        r.font.color.rgb = color
    return r


def add_rich_paragraph(doc, tokens, space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                       left_indent_cm=0.0, first_line_indent_cm=0.0, keep_with_next=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.15
    if left_indent_cm:
        pf.left_indent = Cm(left_indent_cm)
    if first_line_indent_cm:
        pf.first_line_indent = Cm(first_line_indent_cm)
    pf.keep_with_next = keep_with_next

    for tok in tokens:
        if isinstance(tok, str):
            add_run_styled(p, tok)
        else:
            txt, opts = tok
            add_run_styled(p, txt, **opts)
    return p


def add_heading_custom(doc, text: str, level: int = 1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.keep_with_next = True
    pf.line_spacing = 1.15
    if level == 1:
        pf.space_before = Pt(6)
        pf.space_after = Pt(8)
        add_run_styled(p, text, bold=True, size_pt=15.0, color=NAVY)
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="12" w:space="4" w:color="{NAVY_HEX}"/>'
            f'</w:pBdr>'
        )
        pPr.append(pBdr)
    elif level == 2:
        pf.space_before = Pt(11)
        pf.space_after = Pt(4)
        add_run_styled(p, text, bold=True, size_pt=12.0, color=NAVY)
    else:
        pf.space_before = Pt(8)
        pf.space_after = Pt(3)
        add_run_styled(p, text, bold=True, italic=False, size_pt=10.8, color=SLATE)
    return p


def add_figure_block(doc, img_path: Path, caption_tokens, width_in: float = 6.2):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.line_spacing = 1.1
    for tok in caption_tokens:
        if isinstance(tok, str):
            add_run_styled(p_cap, tok, italic=True, size_pt=9.2, color=MUTED)
        else:
            txt, opts = tok
            merged = {"italic": True, "size_pt": 9.2, "color": MUTED}
            merged.update(opts)
            add_run_styled(p_cap, txt, **merged)


def add_styled_table(doc, title: str, headers: list, rows: list, col_widths_cm: list, center_cols=None):
    center_cols = set(center_cols or [])
    p_t = doc.add_paragraph()
    p_t.paragraph_format.space_before = Pt(8)
    p_t.paragraph_format.space_after = Pt(4)
    p_t.paragraph_format.keep_with_next = True
    add_run_styled(p_t, title, bold=True, size_pt=10.0, color=NAVY)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top=80, bottom=80, left=95, right=95)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx in center_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_run_styled(p, h_text, bold=True, size_pt=9.2, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        bg = ZEBRA_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, cell_content in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg != "FFFFFF":
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=95, right=95)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx in center_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            if isinstance(cell_content, str):
                add_run_styled(p, cell_content, bold=(c_idx == 0), size_pt=8.9, color=BODY_COLOR)
            else:
                for tok in cell_content:
                    if isinstance(tok, str):
                        add_run_styled(p, tok, size_pt=8.9, color=BODY_COLOR)
                    else:
                        txt, opts = tok
                        merged = {"size_pt": 8.9, "color": BODY_COLOR}
                        merged.update(opts)
                        add_run_styled(p, txt, **merged)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_run_styled(p, "ROSE5770 Mini-Project  |  Section 3: System Design and Methodology    Page ",
                   italic=True, size_pt=8.5, color=MUTED)
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def build_docx():
    base = Path(__file__).resolve().parent
    out_docx = base / "Section3_System_Design_and_Methodology.docx"

    doc = Document()

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.1)
    sec.bottom_margin = Cm(2.1)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    add_page_number_footer(sec)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10.5)

    # ==================== SECTION TITLE ====================
    add_heading_custom(doc, "3. System Design and Methodology", level=1)

    add_rich_paragraph(
        doc,
        [("Note for team merge: Figures 3.1–3.10 and Tables 3.1–3.2 are 100% self-created and excluded from the 3,000-word limit; renumber sequentially during final assembly.", {"italic": True, "size_pt": 9.0, "color": MUTED})],
        space_after=8, align=WD_ALIGN_PARAGRAPH.LEFT
    )

    # ==================== 3.1 ====================
    add_heading_custom(doc, "3.1 Overall Decentralized Autonomous Swarm Architecture", level=2)
    add_rich_paragraph(doc, [
        "Aligned with the studied autonomous unmanned system framework, our solution integrates four homogeneous multi-rotor UAVs, an Ad-hoc Mesh network, and a GIS-enabled Ground Control Station (GCS) into a closed-loop decentralized swarm (",
        ("Figure 3.1", {"bold": True}),
        "). Each UAV autonomously executes onboard perception, state estimation, trajectory optimization, and flight control while asynchronously exchanging compact state vectors, B-spline trajectories, and georeferenced fire alerts with peers. Eliminating central real-time command removes single-point failure: if one UAV loses cellular signal behind a steep ridge or returns for battery replacement, the remaining aircraft autonomously rebalance coverage without interrupting fire monitoring."
    ])

    add_figure_block(
        doc,
        base / "outputs" / "figure2_system_architecture.png",
        [("Figure 3.1. ", {"bold": True}), "Self-created decentralized multi-UAV swarm system architecture mapped directly to the studied autonomous unmanned system framework."],
        width_in=6.3
    )

    # ==================== 3.2 ====================
    add_heading_custom(doc, "3.2 Hardware Platform, SimReady 3D Model, and Mountain Communication", level=2)
    add_rich_paragraph(doc, [
        "Each UAV uses a 650 mm woven carbon-fiber X4 airframe with an exact ",
        ("4.50 kg", {"bold": True}),
        " maximum takeoff weight (MTOW)—",
        ("1.52 kg", {"bold": True}),
        " carbon airframe and T-skid landing gear; ",
        ("2.27 kg", {"bold": True}),
        " four-motor propulsion, 40A ESCs, rotors, and 6S LiPo battery; ",
        ("0.61 kg", {"bold": True}),
        " flight/edge compute, navigation, and communication suite; and ",
        ("0.10 kg", {"bold": True}),
        " active two-axis gimbal—satisfying Hong Kong CAD Category A2 limits (250 g–7 kg). As itemized in ",
        ("Table 3.1", {"bold": True}),
        " and mirrored module-by-module in our audited SimReady Filament PBR MuJoCo 3D hardware blueprint (",
        ("Figure 3.2", {"bold": True}),
        ") and six-stage exploded assembly teardown (",
        ("Figure 3.3", {"bold": True}),
        "; 42 watertight CAD .obj meshes, 14 four-channel PBR texture maps, and 37 color-coded multi-part group=\"3\" collision primitives), a vibration-damped ",
        ("Pixhawk/PX4 Cube", {"bold": True}),
        " handles deterministic flight control while a finned ",
        ("NVIDIA Jetson Orin Nano", {"bold": True}),
        " runs edge AI and planning. Four arm-mounted ",
        ("40A ESCs", {"bold": True}),
        " drive vented brushless motors at exact X4 sites (±0.23 m, ±0.23 m), powered by a fireproof ",
        ("6S 16,000 mAh LiPo", {"bold": True}),
        " pack (~40 min endurance). An articulated ",
        ("two-axis stabilized gimbal", {"bold": True}),
        " carries an electro-optical (EO) zoom camera for faint early smoke and a long-wave infrared (LWIR) thermal imager for canopy penetration. Because 4G/5G drops in steep country-park valleys (e.g., Pat Sin Leng, Tai Mo Shan), a rear ",
        ("Ad-hoc Mesh radio", {"bold": True}),
        " (dual MIMO, 300 m range) relays multi-hop alerts, while an ",
        ("ADS-B In receiver", {"bold": True}),
        " (1090 MHz) enables automated airspace yielding to Government Flying Service (GFS) helicopters."
    ])

    add_styled_table(
        doc,
        "Table 3.1. Unified Hardware Specifications and 1-to-1 SimReady MuJoCo Model Mapping of Each UAV Unit",
        ["Subsystem", "Specification / Selected Component", "1-to-1 SimReady MuJoCo Representation & Role"],
        [
            [
                "Airframe & Gear",
                ["650 mm woven carbon X4; ", ("4.50 kg", {"bold": True}), " MTOW (", ("1.52 kg", {"bold": True}), " frame/skids)"],
                "Chamfered plates, 8 CNC standoffs, PDB, folding clamps, carbon T-skids; fits HK CAD Cat A2"
            ],
            [
                "Propulsion & Power",
                ["4× BLDC + 40A ESCs + NACA props; 6S 16 Ah LiPo (", ("2.27 kg", {"bold": True}), ")"],
                ["4 individual motor-site actuators (0–24 N + yaw torque); ", ("~40 min", {"bold": True}), ", ", ("8 m/s", {"bold": True}), " at ", ("70 m", {"bold": True}), " AGL"]
            ],
            [
                "Flight & Edge Compute",
                "Pixhawk / PX4 Cube (damped) + NVIDIA Jetson Orin Nano",
                "Decoupled damped PX4 (200 Hz control) & 11-fin fan-cooled Jetson (640px edge AI/planning)"
            ],
            [
                "Perception Payload",
                ["Active 2-axis EO zoom + LWIR gimbal (", ("0.10 kg", {"bold": True}), ", ~58 m FOV)"],
                "Articulated roll/pitch servo joints countering UAV tilt; EO smoke + thermal ΔT check"
            ],
            [
                "Navigation Sensors",
                "RTK-GNSS mast + 9-DOF IMU + barometer + Laser Altimeter",
                "Native <accelerometer>, <gyro>, <magnetometer>, <framepos>, <rangefinder>"
            ],
            [
                "Comms & Safety",
                "Ad-hoc Mesh (dual MIMO, 300 m) + 4G/5G paddle + ADS-B In",
                "Distinct rear/side antenna assemblies; multi-hop valley relay & GFS helicopter deconfliction"
            ],
        ],
        col_widths_cm=[3.3, 6.2, 7.1],
    )

    add_figure_block(
        doc,
        base / "mujoco_sim" / "outputs" / "mujoco_uav_annotated_blueprint.png",
        [("Figure 3.2. ", {"bold": True}), "Self-created Filament PBR (mjrf) 1-to-1 MuJoCo hardware blueprint of the audited SimReady 4.50 kg / 650 mm carbon X4 UAV, illustrating exact module-by-module correspondence with Table 3.1 across front-3/4 and rear-3/4 studio views."],
        width_in=6.35
    )

    add_figure_block(
        doc,
        base / "mujoco_sim" / "outputs" / "mujoco_uav_exploded_poster.png",
        [("Figure 3.3. ", {"bold": True}), "Self-created six-batch 3D exploded subsystem teardown rendered in MuJoCo Filament PBR (mjrf), sequentially exposing all 42 watertight CAD components across Table 3.1's six hardware groups. Standalone hardware modeling videos (mujoco_uav_exploded_breakdown.mp4, 27.6 s; mujoco_uav_pbr_turntable.mp4, 10.0 s) are packaged separately from the operational mission demonstrations for oral presentation."],
        width_in=6.35
    )

    # ==================== 3.3 ====================
    add_heading_custom(doc, "3.3 Positioning, State Estimation, and Ray–DEM Fire Geolocation", level=2)
    add_rich_paragraph(doc, [
        "Each UAV estimates 3D pose (",
        ("p", {"bold": True}), ", ", ("R", {"bold": True}),
        ") and velocity ",
        ("v", {"bold": True}),
        " via an Extended Kalman Filter (EKF) fusing RTK-GNSS, 9-DOF IMU, and downward laser altimeter readings (verified in MuJoCo <rangefinder> at ",
        ("0.040 m", {"bold": True}),
        " mean error under gust tilt). To avoid flat-ground projection errors on steep Hong Kong slopes, each confirmed smoke/flame centroid (",
        ("u", {"italic": True}), ", ", ("v", {"italic": True}),
        ") is back-projected using camera intrinsics ",
        ("K", {"bold": True}),
        " and EKF pose to intersect the Hong Kong Lands Department Digital Elevation Model (DEM). Across 200 simulated hillside views (",
        ("Figure 3.5a–b", {"bold": True}),
        "), Ray–DEM intersection reduced mean geolocation error from ",
        ("20.81 m", {"bold": True}),
        " to ",
        ("0.79 m", {"bold": True}),
        " (", ("-96.2%", {"bold": True}), ") before multi-UAV fusion at the GIS map."
    ])

    # ==================== 3.4 ====================
    add_heading_custom(doc, "3.4 Dynamic Modelling and Cascaded Flight Control", level=2)
    add_rich_paragraph(doc, [
        "Each quadrotor follows 6-DOF rigid-body dynamics actuated by four individual rotor thrusts (0–24 N) and reaction yaw torques via X4 mixing. PX4 executes a two-stage cascaded PID controller (",
        ("Figure 3.4a", {"bold": True}),
        ")—outer position/velocity loop feeding inner attitude/rate stabilization—while active two-axis gimbal servos cancel airframe tilt to keep optics horizon-locked. An Extended State Observer (ESO) provides wind-gust feedforward alongside ±15° tilt clamping, anti-windup, and thrust saturation limits. Under a ",
        ("10 m/s", {"bold": True}),
        " ridge crosswind (",
        ("Figure 3.4b–d", {"bold": True}),
        "), PID+ESO cut peak hover drift by ",
        ("73.3%", {"bold": True}),
        " (", ("0.25 m", {"bold": True}), " vs. ", ("0.93 m", {"bold": True}),
        "; steady error ", ("0.096 m", {"bold": True}),
        "), keeping tilt within ", ("14.86°", {"bold": True}),
        " and motor load at ", ("49.5%", {"bold": True}), "."
    ])

    add_figure_block(
        doc,
        base / "outputs" / "figure_s2_cascaded_pid_control.png",
        [("Figure 3.4. ", {"bold": True}), "Self-created two-stage cascaded PID + ESO control block diagram (a) and nonlinear 6-DOF 10 m/s ridge-gust rejection benchmark comparing standard PID against proposed PID+ESO (b–d)."],
        width_in=6.3
    )

    # ==================== 3.5 ====================
    add_heading_custom(doc, "3.5 Two-Stage Swarm Motion Planning and Collision Avoidance", level=2)

    add_heading_custom(doc, "3.5.1 Stage 1: Risk-Weighted Voronoi Coverage Patrol", level=3)
    add_rich_paragraph(doc, [
        "Using Hong Kong Observatory wind forecasts, dryness indices, and historical hotspots, the GCS generates a prior fire-risk map ",
        ("P", {"italic": True}), "(", ("x", {"italic": True}), ", ", ("y", {"italic": True}),
        "). Risk-weighted Voronoi partitioning assigns non-overlapping cells to the four UAVs, each following a 7th-order ",
        ("C", {"italic": True}), ("4", {"sup": True}),
        "-continuous minimum-snap polynomial trajectory (Mellinger & Kumar, 2011) that cuts peak acceleration by ",
        ("49.8%", {"bold": True}),
        " and RMS jerk by ",
        ("78.8%", {"bold": True}),
        " over piecewise-linear turns (",
        ("Figure 3.5c", {"bold": True}), ")."
    ])

    add_figure_block(
        doc,
        base / "outputs" / "figure_s3_ray_dem_minsnap.png",
        [("Figure 3.5. ", {"bold": True}), "Self-created validation of Ray–DEM hillside geolocation across 200 viewpoints (a–b) and 7th-order ", ("C", {"italic": True}), ("4", {"sup": True}), " minimum-snap patrol smoothness against piecewise-linear cornering (c)."],
        width_in=6.35
    )

    add_heading_custom(doc, "3.5.2 Stage 2: APF and EGO-Swarm Perimeter Tracking with Reciprocal Avoidance", level=3)
    add_rich_paragraph(doc, [
        "Upon three-frame ignition confirmation and a Mesh FIRE_ALERT, the swarm orbits a standoff ring (",
        ("d", {"italic": True}), ("obs", {"sub": True}), " = 26 m) outside the expanding flame edge by combining Tanner's Artificial Potential Field (APF) (Tanner et al., 2003) with EGO-Swarm decentralized B-spline refinement (Zhou et al., 2021). Three forces govern each aircraft: (1) cyclic azimuth attraction (Δφ = 2π / ",
        ("N", {"italic": True}), ("active", {"sub": True}),
        ") preventing crossing paths; (2) inter-agent repulsion enforcing ",
        ("d", {"italic": True}), ("ij", {"sub": True, "italic": True}),
        " ≥ 25 m; and (3) a thermal-core barrier keeping ",
        ("d", {"italic": True}), ("fire", {"sub": True}),
        " ≥ 15 m outside flames. Local trajectories minimize min",
        ("Q", {"sub": True, "bold": True}),
        " {ω", ("s", {"sub": True, "italic": True}), " ", ("J", {"italic": True}), ("s", {"sub": True, "italic": True}),
        " + ω", ("d", {"sub": True, "italic": True}), " ", ("J", {"italic": True}), ("d", {"sub": True, "italic": True}),
        " + ω", ("c", {"sub": True, "italic": True}), " ", ("J", {"italic": True}), ("c", {"sub": True, "italic": True}),
        " + ω", ("w", {"sub": True, "italic": True}), " ", ("J", {"italic": True}), ("w", {"sub": True, "italic": True}),
        "} (smoothness, feasibility, fire clearance, reciprocal avoidance) via peer trajectory sharing."
    ])

    # ==================== 3.6 ====================
    add_heading_custom(doc, "3.6 Distributed Task Planning and Battery-Swap Relay", level=2)
    add_rich_paragraph(doc, [
        "An onboard Behavior Tree coordinates five states: ",
        ("Risk-Map Patrol", {"italic": True}), ", ",
        ("3-Frame Verification", {"italic": True}), ", ",
        ("Perimeter Tracking", {"italic": True}), ", ",
        ("Battery-Swap Relay", {"italic": True}), ", and ",
        ("Helicopter Yield", {"italic": True}),
        ". To monitor multi-hour fires beyond the 40 min flight limit, any UAV reaching 30% State of Charge (SoC) broadcasts LEAVING and follows a fire-avoiding tangent Return-to-Home (RTH) detour to the valley swap pad, while the three remaining aircraft rebalance from 90° to 120° spacing until the recharged node rejoins."
    ])

    # ==================== 3.7 ====================
    add_heading_custom(doc, "3.7 Multi-Level Simulation and End-to-End Section 4 Integration", level=2)
    add_rich_paragraph(doc, [
        "Five complementary verification layers validated the complete system (",
        ("Table 3.2", {"bold": True}), "):"
    ], space_after=4)

    add_rich_paragraph(doc, [
        ("1. 2.5D/3D Hillside Benchmark (swarm_sim.py, swarm_3d_sim.py, Figure 3.6): ", {"bold": True}),
        "Over a 500 m × 500 m Hong Kong DEM with a monsoon-driven elliptical fire spread model (Rothermel, 1972), the 4-UAV swarm detected ignition in ",
        ("13.0 s", {"bold": True}), " vs. ", ("148.0 s", {"bold": True}),
        " for a single UAV (", ("-91.2%", {"bold": True}), ") and sustained ",
        ("96.0%", {"bold": True}), " coverage (", ("99.9%", {"bold": True}),
        " during UAV-2's ", ("87.0–172.0 s", {"bold": True}),
        " relay) vs. ", ("31.5%", {"bold": True}),
        " post-detection baseline, with ", ("zero collisions", {"bold": True}),
        " (min ", ("34.4 m", {"bold": True}), ") and ", ("zero fire breaches", {"bold": True}),
        " (min ", ("20.6 m", {"bold": True}), ")."
    ], left_indent_cm=0.55, first_line_indent_cm=-0.35, space_after=4)

    add_rich_paragraph(doc, [
        ("2. 30-Trial Monte Carlo & Safety Ablation (monte_carlo_eval.py): ", {"bold": True}),
        "Across 30 randomized ignitions and wind headings (",
        ("N", {"italic": True}), " ∈ {1, 2, 4, 6}), ",
        ("4 UAVs", {"bold": True}), " proved cost-optimal (",
        ("15.9 ± 15.1 s", {"bold": True}), " detection, ", ("-85.6%", {"bold": True}),
        "; ", ("99.9%", {"bold": True}),
        " coverage), while disabling the APF/reciprocal safety barrier increased breach rate from ",
        ("0.0%", {"bold": True}), " to ", ("36.7%", {"bold": True}), "."
    ], left_indent_cm=0.55, first_line_indent_cm=-0.35, space_after=4)

    add_rich_paragraph(doc, [
        ("3. SimReady MuJoCo 6-DOF Rigid-Body Physics (mujoco_sim/, Todorov et al., 2012, Figure 3.7): ", {"bold": True}),
        "The standalone SimReady UAV asset passed all 7 static/PBR/mesh hygiene checks (",
        ("0 warnings", {"bold": True}), ", ", ("0", {"bold": True}), " collider ray gaps, ",
        ("-0.008 mm", {"bold": True}), " resting hover) and 10 physical drop, articulation, and thin-slab impact scenarios. At 200 Hz RK4 with four individual motor actuators and active gimbals, single-UAV tests verified S-curve avoidance (",
        ("0.322 m", {"bold": True}), " RMSE) and 10 m/s gust rejection (",
        ("0.193 m", {"bold": True}), " drift, ", ("14.89°", {"bold": True}),
        " peak tilt), while the 4-UAV 3D <hfield> swarm confirmed collision-free tracking and RTH self-healing (",
        ("42.5 m", {"bold": True}), " eq. min separation; ", ("0 collisions", {"bold": True}), ")."
    ], left_indent_cm=0.55, first_line_indent_cm=-0.35, space_after=4)

    add_rich_paragraph(doc, [
        ("4. Section 4 ↔ Section 3 Closed-Loop Integration & Live FPV Mission (integration/, Figures 3.8–3.9): ", {"bold": True}),
        "Directly binding Section 4's ConfirmationGate, wind_forecast.project_perimeter, and upgraded 640×640 YOLOv8n ONNX detector (v8n_aerial_aug.onnx, ",
        ("48.5 FPS", {"bold": True}), ", ", ("24.4 ms", {"bold": True}),
        " p95 CPU latency on 720p EO input) to Section 3's Ray–DEM localizer and APF planner eliminated ",
        ("100%", {"bold": True}), " of false swarm dispatches across three Hong Kong confusers (",
        ("0/3", {"bold": True}), " vs. ", ("3/3", {"bold": True}),
        " RGB-only), geolocated confirmed ignition to ", ("0.39 m", {"bold": True}),
        " in HK WGS-84 GeoJSON, and boosted expanded-fire 15 s downwind-front coverage by ",
        ("+5.2 pp", {"bold": True}), " (", ("89.7%", {"bold": True}), " vs. ",
        ("84.6%", {"bold": True}), "; ", ("97.7%", {"bold": True}), " overall; ",
        ("6/6", {"bold": True}), " automated contract tests passing). Running v8n_aerial_aug.onnx live on UAV-3's stabilized MuJoCo EO/LWIR gimbal feed (",
        ("Figure 3.9", {"bold": True}), ") further demonstrated ", ("0", {"bold": True}),
        " false alarms during ridge patrol, autonomous confirmation and intercept (",
        ("87.8%", {"bold": True}), " post-confirm live detection rate; ",
        ("50.7 FPS", {"bold": True}), " / ", ("19.7 ms", {"bold": True}),
        " in the multi-camera director cut), and collision-free 4-UAV APF tracking + UAV-2 RTH relay (",
        ("44.7 m", {"bold": True}), " min separation; ", ("0 collisions", {"bold": True}), ")."
    ], left_indent_cm=0.55, first_line_indent_cm=-0.35, space_after=4)

    add_rich_paragraph(doc, [
        ("5. True 1:1 Clear Water Bay Country Park End-to-End Mission (build_cwb_scene.py, render_cwb_keynote_cinema.py, Figure 3.10): ", {"bold": True}),
        "Deploying the audited 6-DOF UAVs over a real ", ("1.66 km × 1.66 km", {"bold": True}),
        " Hong Kong Clear Water Bay DEM populated with ", ("1,148", {"bold": True}),
        " subtropical trees, a rooftop Fire Station GCS, and two ", ("8.6 m", {"bold": True}),
        " HK FSD fire engines verified the full rooftop-launch-to-suppression chain in a standalone ",
        ("65.0 s", {"bold": True}),
        " mission film (separated from the hardware modeling videos, with distance-adaptive 3D overview quadrotors and continuous 3D overview-to-FPV gimbal transitions). Live v8n_aerial_aug.onnx (",
        ("29.1 ms", {"bold": True}), " mean / ", ("34.4 FPS", {"bold": True}),
        ") confirmed ignition at ", ("9.3 s", {"bold": True}), " (", ("1.15 m", {"bold": True}),
        " Ray–DEM WGS-84 error), completed bidirectional RF alert/ACK transmission and two-hop UAV-3 (+74 m AGL) Ad-hoc Mesh relay to the Fire Station GCS mast for FSD dispatch, and maintained ",
        ("44.6 m", {"bold": True}), " minimum inter-UAV separation with ", ("0 collisions", {"bold": True}), "."
    ], left_indent_cm=0.55, first_line_indent_cm=-0.35, space_after=6)

    add_styled_table(
        doc,
        "Table 3.2. Summary of Multi-Level Quantitative Verification Results (section3_system_design/)",
        ["Verification Module", "Baseline / Ablation", "Proposed Design", "Quantified Improvement"],
        [
            [
                "210 s Hillside Benchmark (Single vs. 4-UAV)",
                "148.0 s / 31.5% cov",
                [("13.0 s / 96.0% cov", {"bold": True})],
                [("-91.2%", {"bold": True}), " latency; ", ("99.9%", {"bold": True}), " 3-UAV relay"]
            ],
            [
                "30-Trial Monte Carlo Detection (N=1 vs. N=4)",
                "110.7 ± 39.6 s",
                [("15.9 ± 15.1 s", {"bold": True})],
                [("-85.6%", {"bold": True}), " detection latency"]
            ],
            [
                "30-Trial Monte Carlo Coverage (N=1 vs. N=4)",
                "31.3 ± 12.5%",
                [("99.9 ± 0.2%", {"bold": True})],
                [("+68.6 pp", {"bold": True}), " steady perimeter coverage"]
            ],
            [
                "Safety Ablation Breach Rate (Barrier OFF vs. ON)",
                "36.7% (min 2.7 m)",
                [("0.0% (min 33.2 m)", {"bold": True})],
                [("100%", {"bold": True}), " breach elimination"]
            ],
            [
                "6-DOF PID 10 m/s Gust Rejection (Std vs. PID+ESO)",
                "0.93 m peak drift",
                [("0.25 m peak drift", {"bold": True})],
                [("-73.3%", {"bold": True}), " drift; ", ("0.096 m", {"bold": True}), " steady error"]
            ],
            [
                "Ray–DEM Geolocation (200 Views: Flat vs. Ray–DEM)",
                "20.81 m mean err",
                [("0.79 m mean err", {"bold": True})],
                [("-96.2%", {"bold": True}), " error (P95 66.2 → 1.66 m)"]
            ],
            [
                "Minimum-Snap Patrol Smoothness (Linear vs. Min-Snap)",
                ["1.98 m/s", ("3", {"sup": True}), " RMS jerk"],
                [("0.42 m/s", {"bold": True}), ("3", {"bold": True, "sup": True}), (" RMS jerk", {"bold": True})],
                [("-78.8%", {"bold": True}), " jerk; ", ("-49.8%", {"bold": True}), " peak accel"]
            ],
            [
                "SimReady MuJoCo 6-DOF Physics (mujoco_sim/)",
                "7+10 audit + <hfield>",
                [("PASS; 0.193 m; 0 coll.", {"bold": True})],
                ["S-curve ", ("0.322 m", {"bold": True}), "; sep ", ("42.5 m", {"bold": True}), " eq.; LiDAR ", ("0.04 m", {"bold": True})]
            ],
            [
                "Section 4 ↔ 3 Closed-Loop (integration/)",
                "3/3 RGB false; 84.6% front",
                [("0/3 false; 89.7% front", {"bold": True})],
                [("+5.2 pp", {"bold": True}), " downwind; ", ("0.39 m", {"bold": True}), " alert; ", ("48.5 FPS", {"bold": True}), " (640px)"]
            ],
            [
                "Live 640px EO/LWIR FPV + Hybrid Swarm",
                "Patrol → Detect → Relay",
                [("0 false; 44.7 m; 0 coll.", {"bold": True})],
                [("50.7 FPS", {"bold": True}), " (19.7 ms); ", ("87.8%", {"bold": True}), " live lock; ", ("6/6", {"bold": True}), " tests"]
            ],
            [
                "1:1 Clear Water Bay Full Mission (mujoco_sim/)",
                "1.66 km DEM · 1,148 trees",
                [("9.3 s lock; 1.15 m; 0 coll.", {"bold": True})],
                [("34.4 FPS", {"bold": True}), " (29.1 ms); ", ("44.6 m", {"bold": True}), " sep; ", ("2-hop", {"bold": True}), " relay"]
            ],
        ],
        col_widths_cm=[5.2, 3.5, 3.6, 4.3],
        center_cols=[1, 2],
    )

    add_figure_block(
        doc,
        base / "outputs" / "figure4_swarm_simulation.png",
        [("Figure 3.6. ", {"bold": True}), "Self-created 2.5D multi-UAV cooperative simulation results: (a) Stage 1→2 Voronoi patrol and fire summon; (b) Stage 3 tangent RTH detour of UAV-2 and 3-UAV self-healing; (c) real-time perimeter coverage comparison; (d) inter-UAV and fire-core safety clearance verification."],
        width_in=6.05
    )

    add_figure_block(
        doc,
        base / "mujoco_sim" / "outputs" / "mujoco_swarm_showcase.png",
        [("Figure 3.7. ", {"bold": True}), "Self-created MuJoCo 6-DOF full-physics 3D renders: (a) Filament PBR SimReady 4.50 kg UAV model; (b) Stage 1→2 hillside patrol and volumetric fire summon; (c) Stage 2 4-UAV APF perimeter ring with stabilized EO/LWIR gimbals; (d) Stage 3 UAV-2 tangent RTH descent and 3-UAV self-healing."],
        width_in=6.25
    )

    add_figure_block(
        doc,
        base / "integration" / "outputs" / "figure_s5_end_to_end_integration.png",
        [("Figure 3.8. ", {"bold": True}), "Self-created Section 4 ↔ Section 3 end-to-end closed-loop verification: (a) adversarial HK confuser rejection and Ray–DEM alert localization; (b) Section 4 ConfirmationGate thermal ΔT and 2-hit persistence filtering; (c) Section 4 15 s wind-spread projection steering Section 3 downwind-prioritized APF formation; (d) closed-loop downwind coverage gain and live 640×640 v8n_aerial_aug.onnx edge latency scorecard."],
        width_in=6.2
    )

    add_figure_block(
        doc,
        base / "integration" / "outputs" / "hybrid_director_storyboard.png",
        [("Figure 3.9. ", {"bold": True}), "Self-created 6-frame storyboard from the 22.9 s multi-camera hillside demonstration (hybrid_swarm_fpv_demo.mp4), showing transition from 4-UAV patrol (1–2) into UAV-3's live EO/LWIR gimbal executing 640×640 v8n_aerial_aug.onnx + thermal confirmation and fire intercept (3, 5), followed by 4-UAV APF tracking and UAV-2 RTH self-healing with live FPV picture-in-picture (4, 6)."],
        width_in=6.35
    )

    add_figure_block(
        doc,
        base / "mujoco_sim" / "outputs" / "cwb_mission_demo_storyboard.png",
        [("Figure 3.10. ", {"bold": True}), "Self-created 12-beat storyboard from the standalone 65.0 s true-1:1 Clear Water Bay Country Park mission demonstration (ROSE5770_ClearWaterBay_Mission_Demo.mp4, cleanly separated from the hardware modeling videos with no intro sequence), illustrating Fire Station rooftop launch (1–2), 3D canopy patrol and live 640×640 v8n_aerial_aug.onnx + thermal fire lock at 1.15 m Ray–DEM error (3–4), bidirectional RF alert/ACK handshake to the GCS mast (5), two-stage wind- and DEM-informed 3D corridor planning (6–7), synchronized 3-UAV rooftop takeoff and 4-UAV Ad-Hoc Mesh tracking with modeled 3D overview quadrotors (8–10), two-hop UAV-3 (+74 m) relay dispatching two 1:1 HK FSD fire engines (11), and targeted suppression to 0% flames (12). Companion Monte Carlo (figure_s1_monte_carlo_ablation.png), 6-view SimReady audit (mujoco_uav_6view_inspection.png), and seven HD MP4 presentation videos are archived in the repository."],
        width_in=6.4
    )

    # ==================== REFERENCES (APA 6th) ====================
    add_heading_custom(doc, "References (APA 6th — Section 3 Citations)", level=2)

    refs = [
        [
            "Mellinger, D., & Kumar, V. (2011). Minimum snap trajectory generation and control for quadrotors. In ",
            ("2011 IEEE International Conference on Robotics and Automation (ICRA)", {"italic": True}),
            " (pp. 2520–2525). IEEE. https://doi.org/10.1109/ICRA.2011.5980409"
        ],
        [
            "Rothermel, R. C. (1972). ",
            ("A mathematical model for predicting fire spread in wildland fuels", {"italic": True}),
            " (Research Paper INT-115). Ogden, UT: U.S. Department of Agriculture, Forest Service, Intermountain Forest and Range Experiment Station."
        ],
        [
            "Tanner, H. G., Jadbabaie, A., & Pappas, G. J. (2003). Stable flocking of mobile agents, Part I: Fixed topology. In ",
            ("42nd IEEE International Conference on Decision and Control (CDC)", {"italic": True}),
            " (Vol. 2, pp. 2010–2015). IEEE. https://doi.org/10.1109/CDC.2003.1272910"
        ],
        [
            "Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. In ",
            ("2012 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)", {"italic": True}),
            " (pp. 5026–5033). IEEE. https://doi.org/10.1109/IROS.2012.6386109"
        ],
        [
            "Zhou, X., Zhu, J., Zhou, H., Xu, C., & Gao, F. (2021). EGO-Swarm: A fully autonomous and decentralized quadrotor swarm system in cluttered environments. In ",
            ("2021 IEEE International Conference on Robotics and Automation (ICRA)", {"italic": True}),
            " (pp. 4101–4107). IEEE. https://doi.org/10.1109/ICRA.2021.9561902"
        ],
    ]

    for ref_tokens in refs:
        add_rich_paragraph(
            doc, ref_tokens,
            space_after=4,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            left_indent_cm=1.27,
            first_line_indent_cm=-1.27,
        )

    doc.save(out_docx)
    print(f"Successfully generated Word report: {out_docx} ({out_docx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_docx()
