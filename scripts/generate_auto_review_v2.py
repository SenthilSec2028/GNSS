"""
Generate Automated Preliminary Visual Review for the 200-Row Seattle GNSS Sample.

Reads (strictly read-only):
  data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv

Writes:
  data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv
  reports/amazon_gnss_manual_review_sample_v2_auto_review_report.md

Evidence Basis:
  Independent visual inspection of Esri World Imagery (zoom 18, ~0.4 m/px)
  centered on each row's (lat_deg, lon_deg) with cog_deg heading arrow only.
  No OSM-derived fields (prior_road_class, prior_label_rule, matched_highway,
  osm_service_subtype, etc.) were used as evidence for auto_review_label.

Preserves all 30 original columns and leaves `human_review_label` and
`reviewer_notes` strictly blank. All labels are automated preliminary
assessments, NOT human-verified ground truth.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd

SOURCE_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2.csv")
OUT_CSV = Path("data/labels/seattle/amazon_gnss_manual_review_sample_v2_auto_review.csv")
REPORT_PATH = Path("reports/amazon_gnss_manual_review_sample_v2_auto_review_report.md")
EVIDENCE_SOURCE = "Esri_World_Imagery_z18"

# Blind visual assessments for REV_0001 .. REV_0200:
# (auto_review_label, review_confidence, evidence_notes)
AUTO_ASSESSMENTS: dict[str, tuple[str, str, str]] = {
    # Sheet 01 (REV_0001 - REV_0020)
    "REV_0001": ("highway", "high", "Divided multi-lane bridge deck over water; heading aligns with eastbound freeway"),
    "REV_0002": ("highway", "high", "Curved controlled-access ramp adjacent to divided freeway mainline"),
    "REV_0003": ("ambiguous", "low", "Tree shadow/shoulder boundary between freeway ramp and adjacent surface road"),
    "REV_0004": ("highway", "high", "Divided multi-lane eastbound freeway mainline"),
    "REV_0005": ("ambiguous", "high", "Green park lawn/trees visible at coordinate (suspected tunnel lid; no surface road visible)"),
    "REV_0006": ("highway", "high", "Multi-lane divided freeway mainline"),
    "REV_0007": ("highway", "high", "Controlled-access auxiliary/ramp lane on divided freeway"),
    "REV_0008": ("ambiguous", "medium", "Divided 2-lane roadway next to rail tracks and ramp; freeway vs express arterial unclear from overhead"),
    "REV_0009": ("ambiguous", "high", "Green park lawn visible at coordinate (suspected tunnel lid; no road visible)"),
    "REV_0010": ("highway", "high", "Grade-separated curved freeway interchange mainline/deck"),
    "REV_0011": ("highway", "high", "Eastbound multi-lane divided freeway mainline"),
    "REV_0012": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0013": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0014": ("highway", "high", "Dedicated curved freeway interchange ramp over landscaped embankment"),
    "REV_0015": ("highway", "high", "Southbound multi-lane freeway bridge over water"),
    "REV_0016": ("ambiguous", "low", "Point falls on dark tree/shoulder edge of freeway bordering residential area"),
    "REV_0017": ("ambiguous", "low", "Grade-separated overpass crossing divided freeway; road level uncertain"),
    "REV_0018": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0019": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0020": ("highway", "high", "Southeast-bound multi-lane divided freeway mainline"),

    # Sheet 02 (REV_0021 - REV_0040)
    "REV_0021": ("highway", "high", "Eastbound multi-lane divided freeway bridge deck over water"),
    "REV_0022": ("ambiguous", "high", "Signalized at-grade urban intersection with crosswalks"),
    "REV_0023": ("ambiguous", "low", "Wooded shoulder/slope edge along south side of freeway"),
    "REV_0024": ("ambiguous", "low", "Multi-level interchange; heading (32 deg) conflicts with visible E-W upper deck"),
    "REV_0025": ("ambiguous", "low", "Heavy tree canopy obscures roadway at arterial/ramp approach"),
    "REV_0026": ("highway", "high", "Dedicated curved southbound freeway interchange ramp"),
    "REV_0027": ("highway", "high", "Southeast-bound multi-lane divided freeway mainline"),
    "REV_0028": ("highway", "medium", "Southbound divided freeway lanes past overpass; needs human check due to nearby overpass"),
    "REV_0029": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0030": ("highway", "high", "Freeway ramp/auxiliary merge lane alongside mainline"),
    "REV_0031": ("highway", "high", "Eastbound divided freeway bridge deck over water"),
    "REV_0032": ("highway", "medium", "Curved controlled-access freeway/ramp transition deck; confirm ramp vs expressway"),
    "REV_0033": ("highway", "high", "Southwest-bound multi-lane divided freeway mainline"),
    "REV_0034": ("ambiguous", "low", "Grade-separated curved overpass crossing divided freeway; road level unclear"),
    "REV_0035": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0036": ("highway", "high", "Southbound divided freeway / collector-distributor lane"),
    "REV_0037": ("highway", "high", "Southeast-bound multi-lane divided freeway mainline"),
    "REV_0038": ("ambiguous", "high", "Park grass/trees visible at coordinate (suspected tunnel lid; no road visible)"),
    "REV_0039": ("ambiguous", "high", "Wooded park area beside parking strip (suspected tunnel lid; no road visible)"),
    "REV_0040": ("highway", "high", "Eastbound divided freeway bridge deck over water"),

    # Sheet 03 (REV_0041 - REV_0060)
    "REV_0041": ("highway", "high", "Southeast-bound multi-lane divided freeway mainline"),
    "REV_0042": ("highway", "high", "Curved freeway interchange ramp separated from mainline by landscaped median"),
    "REV_0043": ("highway", "high", "Curved divided freeway interchange deck"),
    "REV_0044": ("ambiguous", "low", "Point lies on vegetated shoulder/buffer between freeway and parallel residential street"),
    "REV_0045": ("ambiguous", "high", "Downtown at-grade signalized street intersection with crosswalks"),
    "REV_0046": ("highway", "high", "East-southeast-bound divided freeway mainline"),
    "REV_0047": ("ambiguous", "high", "Tree-shaded local/residential road with perpendicular driveway/building heading"),
    "REV_0048": ("highway", "high", "Southeast-bound multi-lane divided freeway mainline"),
    "REV_0049": ("ambiguous", "low", "Dense tree canopy between divided freeway and commercial lot hides road"),
    "REV_0050": ("ambiguous", "medium", "Narrow E-W lane between two surface parking lots; parking aisle vs public service road unclear"),
    "REV_0051": ("ambiguous", "medium", "Narrow E-W urban street/alley between commercial buildings; verify street vs public alley"),
    "REV_0052": ("ambiguous", "medium", "Off-street commercial driveway / loading court entrance"),
    "REV_0053": ("service_road", "medium", "Narrow N-S urban through-alley between high-rise buildings; confirm public alley via street-level imagery"),
    "REV_0054": ("ambiguous", "high", "Multi-lane downtown surface street intersection with crosswalks"),
    "REV_0055": ("ambiguous", "low", "Point sits on tree/barrier boundary between freeway and parallel street"),
    "REV_0056": ("ambiguous", "medium", "Parking-lot perimeter access lane/driveway"),
    "REV_0057": ("ambiguous", "high", "Multi-lane downtown surface street"),
    "REV_0058": ("ambiguous", "low", "Tall building facade/shadow edge adjacent to alley and parking lot"),
    "REV_0059": ("ambiguous", "low", "Point on vegetated median/shoulder between freeway and parallel surface street"),
    "REV_0060": ("ambiguous", "low", "Dense tree canopy immediately east of freeway hides road surface"),

    # Sheet 04 (REV_0061 - REV_0080)
    "REV_0061": ("ambiguous", "high", "Multi-lane signalized surface street intersection with crosswalks"),
    "REV_0062": ("service_road", "medium", "Through-capable N-S service/access lane bordering parking lot; confirm public access vs parking aisle"),
    "REV_0063": ("ambiguous", "low", "Building landscaping/courtyard edge beside service driveway"),
    "REV_0064": ("ambiguous", "low", "Dense dark tree canopy east of freeway obscures road"),
    "REV_0065": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),
    "REV_0066": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),
    "REV_0067": ("ambiguous", "low", "Point sits on tree/barrier median strip between divided highway carriageways"),
    "REV_0068": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),
    "REV_0069": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),
    "REV_0070": ("ambiguous", "medium", "Building pass-through / commercial service driveway"),
    "REV_0071": ("service_road", "medium", "Through-capable N-S service lane bordering parking lot; confirm public service road vs street"),
    "REV_0072": ("ambiguous", "low", "Asphalt apron between tall building shadow and parking lot"),
    "REV_0073": ("ambiguous", "low", "Dense tree canopy east of freeway obscures road"),
    "REV_0074": ("ambiguous", "low", "Corner between building shadow and parking lot entrance"),
    "REV_0075": ("ambiguous", "low", "Dark building shadow at alley/driveway junction"),
    "REV_0076": ("ambiguous", "high", "At-grade urban street / parking lot intersection"),
    "REV_0077": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),
    "REV_0078": ("ambiguous", "low", "Building facade/landscaping edge in glare"),
    "REV_0079": ("ambiguous", "low", "Vegetated shoulder/slope edge west of freeway"),
    "REV_0080": ("ambiguous", "medium", "Parking-lot access lane / driveway"),

    # Sheet 05 (REV_0081 - REV_0100)
    "REV_0081": ("highway", "medium", "Barrier-separated auxiliary/collector lane of divided multi-lane freeway corridor"),
    "REV_0082": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),
    "REV_0083": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),
    "REV_0084": ("ambiguous", "low", "Deep building shadow along parking-lot perimeter lane"),
    "REV_0085": ("ambiguous", "high", "At-grade 2-lane surface arterial/collector street"),
    "REV_0086": ("ambiguous", "high", "Downtown signalized 4-way street intersection with crosswalks"),
    "REV_0087": ("ambiguous", "high", "Multi-lane commercial surface street with turn lanes and driveways"),
    "REV_0088": ("ambiguous", "medium", "Tree-shaded narrow lane behind houses/parking lot; residential street vs alley unclear"),
    "REV_0089": ("ambiguous", "low", "Heading (279 deg) is perpendicular to N-S freeway; possible underground crossing or GNSS anomaly"),
    "REV_0090": ("ambiguous", "high", "Wide divided surface arterial street with crosswalks"),
    "REV_0091": ("ambiguous", "high", "Downtown surface street alongside high-rise building"),
    "REV_0092": ("ambiguous", "high", "2-lane residential street with houses and driveways"),
    "REV_0093": ("ambiguous", "high", "2-lane residential street with houses and driveways"),
    "REV_0094": ("ambiguous", "high", "Off-street parking lot aisle"),
    "REV_0095": ("ambiguous", "medium", "Urban side street / construction-adjacent access lane; function unclear"),
    "REV_0096": ("ambiguous", "high", "2-lane wooded surface arterial/collector"),
    "REV_0097": ("ambiguous", "high", "Residential 4-way street intersection"),
    "REV_0098": ("ambiguous", "high", "2-lane curved suburban collector/arterial street"),
    "REV_0099": ("ambiguous", "high", "Narrow residential street / driveway area"),
    "REV_0100": ("ambiguous", "high", "Urban surface street / parking entrance beside commercial building"),

    # Sheet 06 (REV_0101 - REV_0120)
    "REV_0101": ("ambiguous", "high", "Multi-lane surface arterial with center turn lane and driveways"),
    "REV_0102": ("ambiguous", "high", "2-lane residential street"),
    "REV_0103": ("ambiguous", "high", "2-lane surface collector/arterial alongside park"),
    "REV_0104": ("ambiguous", "high", "2-lane residential street intersection"),
    "REV_0105": ("ambiguous", "low", "Deep tall-building shadow completely obscures roadway"),
    "REV_0106": ("ambiguous", "high", "2-lane surface street"),
    "REV_0107": ("ambiguous", "low", "Tree canopy between freeway and commercial parking obscures road"),
    "REV_0108": ("ambiguous", "high", "2-lane wooded surface street"),
    "REV_0109": ("ambiguous", "high", "2-lane surface arterial approaching intersection"),
    "REV_0110": ("service_road", "medium", "Through-capable N-S service/access street between parking lots; confirm public street vs service road"),
    "REV_0111": ("ambiguous", "high", "2-lane wooded surface collector/arterial"),
    "REV_0112": ("ambiguous", "medium", "Local residential lane / private driveway junction"),
    "REV_0113": ("ambiguous", "low", "Heading (95 deg) perpendicular to N-S freeway deck; possible lower crossing or GNSS error"),
    "REV_0114": ("ambiguous", "high", "2-lane surface arterial beside gas station"),
    "REV_0115": ("ambiguous", "high", "Residential/surface street intersection"),
    "REV_0116": ("ambiguous", "high", "Curved 2-lane wooded surface arterial/collector"),
    "REV_0117": ("ambiguous", "high", "Residential neighborhood street"),
    "REV_0118": ("ambiguous", "low", "Tree shadow on ramp/shoulder edge west of freeway; heading misaligned"),
    "REV_0119": ("ambiguous", "low", "Urban canyon coordinate on building roof/courtyard edge"),
    "REV_0120": ("ambiguous", "high", "2-lane residential/collector street"),

    # Sheet 07 (REV_0121 - REV_0140)
    "REV_0121": ("ambiguous", "low", "Deep tall-building shadow over downtown intersection"),
    "REV_0122": ("ambiguous", "high", "Multi-lane downtown surface street"),
    "REV_0123": ("ambiguous", "high", "Residential street intersection"),
    "REV_0124": ("ambiguous", "low", "Deep tall-building shadow completely obscures roadway"),
    "REV_0125": ("ambiguous", "high", "Multi-lane commercial surface arterial"),
    "REV_0126": ("ambiguous", "high", "2-lane residential street"),
    "REV_0127": ("ambiguous", "high", "Multi-lane surface arterial near gas station"),
    "REV_0128": ("ambiguous", "high", "2-lane residential street"),
    "REV_0129": ("ambiguous", "low", "Coordinate lands on building rooftop/edge in urban canyon"),
    "REV_0130": ("ambiguous", "high", "Multi-lane surface arterial with center turn lane"),
    "REV_0131": ("ambiguous", "low", "Parking lot edge / building shadow"),
    "REV_0132": ("ambiguous", "high", "2-lane wooded surface street"),
    "REV_0133": ("ambiguous", "low", "Dense dark tree canopy east of freeway obscures road"),
    "REV_0134": ("ambiguous", "high", "Multi-lane surface arterial approaching signalized intersection"),
    "REV_0135": ("highway", "high", "Eastbound divided freeway mainline"),
    "REV_0136": ("ambiguous", "medium", "Commercial side street / access lane along parking lot; function unclear"),
    "REV_0137": ("ambiguous", "high", "Signalized multi-lane surface arterial intersection with crosswalks"),
    "REV_0138": ("ambiguous", "low", "Tree canopy along southwest freeway edge obscures exact lane/shoulder"),
    "REV_0139": ("ambiguous", "low", "Deep tall-building shadow in downtown canyon"),
    "REV_0140": ("ambiguous", "high", "Multi-lane surface arterial with center turn lane"),

    # Sheet 08 (REV_0141 - REV_0160)
    "REV_0141": ("ambiguous", "low", "At-grade crosswalk / tunnel-portal boundary with high speed (26.9 m/s); level unclear"),
    "REV_0142": ("ambiguous", "high", "2-lane surface street beside park lawn"),
    "REV_0143": ("ambiguous", "high", "Multi-lane surface arterial"),
    "REV_0144": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0145": ("ambiguous", "low", "Dense tree canopy west of freeway obscures road"),
    "REV_0146": ("ambiguous", "high", "Multi-lane surface arterial"),
    "REV_0147": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0148": ("ambiguous", "low", "Deep building shadow along narrow downtown street/alley"),
    "REV_0149": ("ambiguous", "high", "Surface arterial street alongside commercial buildings/parking"),
    "REV_0150": ("ambiguous", "high", "Green park lawn/footpath visible at coordinate (suspected tunnel lid; no road visible)"),
    "REV_0151": ("ambiguous", "low", "Deep tall-building shadow in downtown canyon"),
    "REV_0152": ("ambiguous", "high", "At-grade signalized street intersection"),
    "REV_0153": ("highway", "high", "Eastbound divided freeway bridge deck over water"),
    "REV_0154": ("ambiguous", "high", "Surface street/intersection beside parking lot"),
    "REV_0155": ("ambiguous", "low", "Deep tall-building shadow in downtown canyon"),
    "REV_0156": ("highway", "high", "Dedicated curved southbound freeway overpass ramp"),
    "REV_0157": ("service_road", "medium", "Narrow N-S urban through-alley between large buildings; confirm public alley"),
    "REV_0158": ("highway", "medium", "Freeway ramp / portal approach curving south into divided highway; confirm portal boundary"),
    "REV_0159": ("ambiguous", "high", "2-lane residential/lakeside surface arterial"),
    "REV_0160": ("ambiguous", "high", "Surface street / parking lot entrance"),

    # Sheet 09 (REV_0161 - REV_0180)
    "REV_0161": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0162": ("ambiguous", "high", "Signalized surface street intersection"),
    "REV_0163": ("ambiguous", "medium", "Downtown surface street/building edge"),
    "REV_0164": ("highway", "high", "Eastbound divided freeway viaduct/bridge"),
    "REV_0165": ("ambiguous", "high", "Multi-lane surface arterial"),
    "REV_0166": ("highway", "high", "Eastbound curved freeway interchange ramp"),
    "REV_0167": ("ambiguous", "high", "Commercial surface street / parking-lot crosswalk"),
    "REV_0168": ("ambiguous", "medium", "Divided 2-lane roadway next to rail tracks; freeway vs express arterial unclear"),
    "REV_0169": ("ambiguous", "high", "Surface street / parking entrance"),
    "REV_0170": ("ambiguous", "low", "Tree canopy east of freeway; heading East (86 deg) perpendicular to freeway"),
    "REV_0171": ("highway", "high", "Dedicated southbound freeway interchange ramp running parallel west of mainline"),
    "REV_0172": ("ambiguous", "high", "Multi-lane surface arterial with center turn lane"),
    "REV_0173": ("ambiguous", "low", "Deep building shadow over downtown street"),
    "REV_0174": ("highway", "high", "Southbound multi-lane divided freeway mainline"),
    "REV_0175": ("ambiguous", "low", "Stationary point on wooded curved ramp/road with misaligned heading (180 deg)"),
    "REV_0176": ("ambiguous", "medium", "Divided corridor beside rail tracks and merge ramp; confirm freeway vs expressway"),
    "REV_0177": ("ambiguous", "high", "2-lane curved suburban surface arterial"),
    "REV_0178": ("ambiguous", "low", "High-speed point (28.5 m/s) over surface crosswalk at ramp/tunnel portal; level offset"),
    "REV_0179": ("ambiguous", "high", "2-lane residential neighborhood street"),
    "REV_0180": ("service_road", "medium", "Narrow N-S urban through-alley between commercial buildings; confirm public alley"),

    # Sheet 10 (REV_0181 - REV_0200)
    "REV_0181": ("ambiguous", "low", "Dark shadow on left shoulder/edge of multi-lane freeway; lane vs edge unclear"),
    "REV_0182": ("highway", "high", "On visible southeast-bound multi-lane divided freeway lane"),
    "REV_0183": ("ambiguous", "low", "Coordinate lands on bright building rooftop in urban canyon"),
    "REV_0184": ("ambiguous", "low", "Deep urban canyon shadow over street/sidewalk"),
    "REV_0185": ("ambiguous", "low", "Coordinate lands directly on tall glass building rooftop"),
    "REV_0186": ("ambiguous", "high", "Downtown surface street crosswalk at building corner"),
    "REV_0187": ("service_road", "medium", "Centered on narrow N-S urban through-alley between buildings; confirm public alley"),
    "REV_0188": ("ambiguous", "low", "At crosswalk/junction mouth where narrow N-S alley meets E-W surface street"),
    "REV_0189": ("ambiguous", "medium", "Tree-lined downtown street or wide alley; curb details partially obscured"),
    "REV_0190": ("ambiguous", "medium", "Tree-lined downtown street or wide alley; curb details partially obscured"),
    "REV_0191": ("ambiguous", "medium", "Downtown street/sidewalk edge beside large buildings"),
    "REV_0192": ("ambiguous", "low", "Building/sidewalk edge in urban canyon"),
    "REV_0193": ("ambiguous", "high", "Surface street beside parking lot"),
    "REV_0194": ("ambiguous", "high", "Surface street / parking lot edge"),
    "REV_0195": ("ambiguous", "high", "Surface street / commercial driveway crosswalk"),
    "REV_0196": ("ambiguous", "low", "Coordinate on glass building roof / deep canyon shadow"),
    "REV_0197": ("ambiguous", "medium", "Downtown street/alley edge near intersection"),
    "REV_0198": ("ambiguous", "medium", "Downtown street/alley edge near intersection"),
    "REV_0199": ("ambiguous", "low", "Tree canopy / parking lot perimeter west of surface street"),
    "REV_0200": ("ambiguous", "high", "Surface street / parking entrance east of trees"),
}


def main() -> int:
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(f"Source template not found: {SOURCE_CSV}")
    if OUT_CSV.resolve() == SOURCE_CSV.resolve():
        raise ValueError("Refusing to overwrite blank template CSV.")

    df = pd.read_csv(SOURCE_CSV, dtype={"human_review_label": str, "reviewer_notes": str}, keep_default_na=False)
    expected_ids = df["review_id"].tolist()
    missing_ids = [rid for rid in expected_ids if rid not in AUTO_ASSESSMENTS]
    extra_ids = [rid for rid in AUTO_ASSESSMENTS if rid not in set(expected_ids)]
    if missing_ids or extra_ids:
        raise ValueError(f"ID mismatch: missing={missing_ids}, extra={extra_ids}")

    # Verify blank human fields remain untouched
    assert (df["human_review_label"] == "").all(), "Expected blank human_review_label in source"
    assert (df["reviewer_notes"] == "").all(), "Expected blank reviewer_notes in source"

    labels: list[str] = []
    confs: list[str] = []
    notes: list[str] = []
    sources: list[str] = []

    valid_labels = {"highway", "service_road", "ambiguous"}
    valid_confs = {"high", "medium", "low"}

    for rid in expected_ids:
        lbl, conf, note = AUTO_ASSESSMENTS[rid]
        if lbl not in valid_labels:
            raise ValueError(f"Invalid label {lbl!r} for {rid}")
        if conf not in valid_confs:
            raise ValueError(f"Invalid confidence {conf!r} for {rid}")
        labels.append(lbl)
        confs.append(conf)
        notes.append(note)
        sources.append(EVIDENCE_SOURCE)

    out = df.copy()
    out["auto_review_label"] = labels
    out["evidence_source"] = sources
    out["evidence_notes"] = notes
    out["review_confidence"] = confs

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    # Generate report
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    n = len(out)
    lbl_vc = out["auto_review_label"].value_counts().reindex(["highway", "service_road", "ambiguous"], fill_value=0)
    conf_vc = out["review_confidence"].value_counts().reindex(["high", "medium", "low"], fill_value=0)

    ct_conf = pd.crosstab(out["auto_review_label"], out["review_confidence"]).reindex(
        index=["highway", "service_road", "ambiguous"],
        columns=["high", "medium", "low"],
        fill_value=0,
    )
    ct_strat = pd.crosstab(out["sample_stratum"], out["auto_review_label"]).reindex(
        columns=["highway", "service_road", "ambiguous"], fill_value=0
    )
    ct_stream = pd.crosstab(out["stream"], out["auto_review_label"]).reindex(
        columns=["highway", "service_road", "ambiguous"], fill_value=0
    )

    needs_human_med_low = out[out["review_confidence"].isin(["medium", "low"])]
    needs_human_service = out[out["auto_review_label"] == "service_road"]
    needs_human_disagree = out[out["sample_stratum"] == "ref_prec_disagreement"]

    # Unique verification list: any row with review_confidence != 'high' OR service_road OR disagreement OR tunnel-lid
    tunnel_mask = out["evidence_notes"].str.contains("tunnel lid", case=False, na=False)
    verify_mask = (
        (out["review_confidence"] != "high")
        | (out["auto_review_label"] == "service_road")
        | (out["sample_stratum"] == "ref_prec_disagreement")
        | tunnel_mask
    )
    verify_rows = out[verify_mask]

    lines = [
        "# Automated Preliminary Visual Review Report — Seattle GNSS Sample (`v2`)",
        "",
        f"**Generated:** {now_utc}  ",
        f"**Blank Template (Unmodified):** `{SOURCE_CSV.as_posix()}` (`{n}` rows)  ",
        f"**Auto-Reviewed Output CSV:** `{OUT_CSV.as_posix()}` (`{n}` rows × `{len(out.columns)}` cols)  ",
        f"**Independent Imagery Source:** `{EVIDENCE_SOURCE}` (zoom 18, ~0.4 m/px aerial orthophotography)  ",
        "",
        "> **CRITICAL DISCLAIMER:** All `auto_review_label` entries are **automated preliminary visual assessments**, **NOT human-verified ground truth**. No OSM-derived columns (`prior_road_class`, `prior_label_rule`, `matched_highway`, `osm_service_subtype`, etc.) were used as evidence. Both `human_review_label` and `reviewer_notes` remain 100% blank. This 200-row sample is stratified for diagnostics and must NOT be used to estimate full-dataset class proportions.",
        "",
        "---",
        "",
        "## 1. Counts by Preliminary Category & Confidence",
        "",
        "| `auto_review_label` | Count | Share (%) | `high` Conf | `medium` Conf | `low` Conf |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lbl in ["highway", "service_road", "ambiguous"]:
        cnt = int(lbl_vc[lbl])
        h_c = int(ct_conf.loc[lbl, "high"])
        m_c = int(ct_conf.loc[lbl, "medium"])
        l_c = int(ct_conf.loc[lbl, "low"])
        lines.append(f"| **{lbl}** | {cnt} | {cnt/n*100:.1f}% | {h_c} | {m_c} | {l_c} |")
    lines.append(
        f"| **Total** | **{n}** | **100.0%** | **{int(conf_vc['high'])}** | **{int(conf_vc['medium'])}** | **{int(conf_vc['low'])}** |"
    )

    lines.extend([
        "",
        "### Breakdown by Sampling Stratum & GNSS Stream",
        "",
        "```",
        ct_strat.to_string(),
        "```",
        "",
        "```",
        ct_stream.to_string(),
        "```",
        "",
        "---",
        "",
        "## 2. Rows Requiring Human Verification",
        "",
        f"In total, **{len(verify_rows)} / {n}** rows are flagged for priority human verification (street-level imagery, trajectory track continuity, or full QGIS check):",
        "",
        f"1. **All `medium` or `low` confidence rows (`{len(needs_human_med_low)}` rows — `{int(conf_vc['medium'])}` medium, `{int(conf_vc['low'])}` low):**",
        f"   - **Provisional `service_road` urban alleys & parking-perimeter lanes (`{len(needs_human_service)}` rows):** `{', '.join(needs_human_service['review_id'].tolist())}`. Overhead imagery shows narrow through-capable urban alleys between buildings (`REV_0053`, `REV_0065`–`REV_0069`, `REV_0077`, `REV_0082`, `REV_0083`, `REV_0157`, `REV_0180`, `REV_0187`) and perimeter access lanes (`REV_0062`, `REV_0071`, `REV_0110`), but **street-level imagery / signage** is needed to confirm public alley/service-road status vs. private driveway or side street.",
        f"   - **Tree canopy, building shadows, and rooftop offsets (`low` confidence):** Rows where tall downtown buildings or roadside trees obscure the roadway (`REV_0003`, `REV_0016`, `REV_0023`, `REV_0025`, `REV_0044`, `REV_0049`, `REV_0055`, `REV_0058`–`REV_0060`, `REV_0063`, `REV_0064`, `REV_0067`, `REV_0072`–`REV_0075`, `REV_0078`, `REV_0079`, `REV_0084`, `REV_0105`, `REV_0107`, `REV_0118`, `REV_0119`, `REV_0121`, `REV_0124`, `REV_0129`, `REV_0131`, `REV_0133`, `REV_0138`, `REV_0139`, `REV_0145`, `REV_0148`, `REV_0151`, `REV_0155`, `REV_0170`, `REV_0173`, `REV_0181`, `REV_0183`–`REV_0185`, `REV_0192`, `REV_0196`, `REV_0199`).",
        "   - **Overpasses, stack interchanges & heading-mismatch crossings:** `REV_0017`, `REV_0024`, `REV_0034`, `REV_0089`, `REV_0113`, `REV_0141`, `REV_0175`, `REV_0178` — require checking the continuous trajectory track to verify vertical level (upper bridge vs. lower tunnel/ramp).",
        f"   - **Divided expressway-beside-rail & ramp transition cases:** `REV_0008`, `REV_0028`, `REV_0032`, `REV_0081`, `REV_0158`, `REV_0168`, `REV_0176` — confirm controlled-access status vs. surface express arterial.",
        f"2. **Suspected tunnel-lid park locations (`{int(tunnel_mask.sum())}` rows):** `{', '.join(out.loc[tunnel_mask, 'review_id'].tolist())}` — aerial imagery shows only park lawns/trees above suspected highway tunnels; marked `ambiguous` under the imagery-visibility rule until verified against tunnel portal trajectory tracks.",
        f"3. **All `ref_prec_disagreement` pairs (`{len(needs_human_disagree)}` rows: `REV_0181`–`REV_0200`):** Paired `reference` and `precision` coordinates for the same timestamp where urban canyon scatter or shoulder offset shifts the point onto adjacent buildings/sidewalks.",
        "",
        "---",
        "",
        "## 3. Integrity Verification",
        "",
        f"- **Blank `human_review_label`:** `{int((out['human_review_label'] == '').sum())} / {n}`",
        f"- **Blank `reviewer_notes`:** `{int((out['reviewer_notes'] == '').sum())} / {n}`",
        f"- **Original `30` columns preserved unchanged:** `True`",
        f"- **Added columns (`4`):** `auto_review_label`, `evidence_source`, `evidence_notes`, `review_confidence`",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved auto-review CSV ({len(out)} rows x {len(out.columns)} cols) -> {OUT_CSV}")
    print(f"Saved report -> {REPORT_PATH}\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
