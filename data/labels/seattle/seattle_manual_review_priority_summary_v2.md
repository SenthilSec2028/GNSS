# Seattle GNSS Manual-Review Priority Summary (`v2`)

**Generated:** 2026-12-03 18:02:41 UTC  
**Total Review Points:** `200` (`P1`–`P4` Priority Cases: `112`; `P5` Spot-Checks: `88`)  

> **Notice:** `auto_review_label` (preliminary imagery assessment) and `prior_road_class` (OSM-derived prior) are **NOT** human-verified ground truth. All `human_review_label` fields remain blank.

---

## Priority Overview

| `review_priority` | Count | Attention Criteria |
|---|---:|---|
| `P1_conflict_with_prior` | 72 | Automated imagery assessment conflicts with OSM `prior_road_class` |
| `P2_service_road_check` | 11 | Remaining `auto_review_label == service_road` rows needing street-level confirmation |
| `P3_low_conf_or_overpass_tunnel` | 18 | Remaining `low`-confidence or overpass/tunnel/portal/perpendicular-crossing rows |
| `P4_medium_conf_or_disagreement` | 11 | Remaining `medium`-confidence or `ref_prec_disagreement` rows |
| `P5_standard_agreement` | 88 | High-confidence open-sky agreements (spot-check sample) |

---

## Priority 1 (`P1_conflict_with_prior`) — Auto/Prior Disagreements (`72` rows)

| `review_id` | `trajectory_id` | `stream` | `auto_review_label` (`conf`) | `prior_road_class` | `priority_reason` | Why Attention Is Needed (`evidence_notes`) |
|---|---|---|---|---|---|---|
| `REV_0003` | `trajectory_02` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence` | Tree shadow/shoulder boundary between freeway ramp and adjacent surface road |
| `REV_0005` | `trajectory_03` | `reference` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict;overpass_tunnel_or_crossing` | Green park lawn/trees visible at coordinate (suspected tunnel lid; no surface road visible) |
| `REV_0008` | `trajectory_04` | `reference` | `ambiguous` (`medium`) | `highway` | `auto_prior_conflict;medium_visual_confidence` | Divided 2-lane roadway next to rail tracks and ramp; freeway vs express arterial unclear from overhead |
| `REV_0009` | `trajectory_01` | `reference` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict;overpass_tunnel_or_crossing` | Green park lawn visible at coordinate (suspected tunnel lid; no road visible) |
| `REV_0016` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence` | Point falls on dark tree/shoulder edge of freeway bordering residential area |
| `REV_0017` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence;overpass_tunnel_or_crossing` | Grade-separated overpass crossing divided freeway; road level uncertain |
| `REV_0022` | `trajectory_03` | `reference` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict` | Signalized at-grade urban intersection with crosswalks |
| `REV_0023` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence` | Wooded shoulder/slope edge along south side of freeway |
| `REV_0024` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence` | Multi-level interchange; heading (32 deg) conflicts with visible E-W upper deck |
| `REV_0025` | `trajectory_01` | `precision` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence` | Heavy tree canopy obscures roadway at arterial/ramp approach |
| `REV_0034` | `trajectory_01` | `precision` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence;overpass_tunnel_or_crossing` | Grade-separated curved overpass crossing divided freeway; road level unclear |
| `REV_0038` | `trajectory_03` | `precision` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict;overpass_tunnel_or_crossing` | Park grass/trees visible at coordinate (suspected tunnel lid; no road visible) |
| `REV_0039` | `trajectory_04` | `precision` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict;overpass_tunnel_or_crossing` | Wooded park area beside parking strip (suspected tunnel lid; no road visible) |
| `REV_0044` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence` | Point lies on vegetated shoulder/buffer between freeway and parallel residential street |
| `REV_0045` | `trajectory_03` | `precision` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict` | Downtown at-grade signalized street intersection with crosswalks |
| `REV_0047` | `trajectory_04` | `precision` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict;overpass_tunnel_or_crossing` | Tree-shaded local/residential road with perpendicular driveway/building heading |
| `REV_0049` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Dense tree canopy between divided freeway and commercial lot hides road |
| `REV_0050` | `trajectory_02` | `reference` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Narrow E-W lane between two surface parking lots; parking aisle vs public service road unclear |
| `REV_0051` | `trajectory_02` | `reference` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Narrow E-W urban street/alley between commercial buildings; verify street vs public alley |
| `REV_0052` | `trajectory_03` | `reference` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Off-street commercial driveway / loading court entrance |
| `REV_0054` | `trajectory_04` | `reference` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict` | Multi-lane downtown surface street intersection with crosswalks |
| `REV_0055` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Point sits on tree/barrier boundary between freeway and parallel street |
| `REV_0056` | `trajectory_02` | `reference` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Parking-lot perimeter access lane/driveway |
| `REV_0057` | `trajectory_02` | `reference` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict` | Multi-lane downtown surface street |
| `REV_0058` | `trajectory_03` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Tall building facade/shadow edge adjacent to alley and parking lot |
| `REV_0059` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Point on vegetated median/shoulder between freeway and parallel surface street |
| `REV_0060` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Dense tree canopy immediately east of freeway hides road surface |
| `REV_0061` | `trajectory_02` | `reference` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict` | Multi-lane signalized surface street intersection with crosswalks |
| `REV_0063` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Building landscaping/courtyard edge beside service driveway |
| `REV_0064` | `trajectory_02` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Dense dark tree canopy east of freeway obscures road |
| `REV_0067` | `trajectory_02` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Point sits on tree/barrier median strip between divided highway carriageways |
| `REV_0070` | `trajectory_02` | `reference` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Building pass-through / commercial service driveway |
| `REV_0072` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Asphalt apron between tall building shadow and parking lot |
| `REV_0073` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Dense tree canopy east of freeway obscures road |
| `REV_0074` | `trajectory_03` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Corner between building shadow and parking lot entrance |
| `REV_0075` | `trajectory_04` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Dark building shadow at alley/driveway junction |
| `REV_0076` | `trajectory_02` | `precision` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict` | At-grade urban street / parking lot intersection |
| `REV_0078` | `trajectory_04` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Building facade/landscaping edge in glare |
| `REV_0079` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Vegetated shoulder/slope edge west of freeway |
| `REV_0080` | `trajectory_04` | `precision` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Parking-lot access lane / driveway |
| `REV_0081` | `trajectory_02` | `precision` | `highway` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Barrier-separated auxiliary/collector lane of divided multi-lane freeway corridor |
| `REV_0084` | `trajectory_04` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Deep building shadow along parking-lot perimeter lane |
| `REV_0110` | `trajectory_01` | `precision` | `service_road` (`medium`) | `ambiguous` | `auto_prior_conflict;auto_service_road` | Through-capable N-S service/access street between parking lots; confirm public street vs service road |
| `REV_0133` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Dense dark tree canopy east of freeway obscures road |
| `REV_0136` | `trajectory_02` | `reference` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Commercial side street / access lane along parking lot; function unclear |
| `REV_0138` | `trajectory_02` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence` | Tree canopy along southwest freeway edge obscures exact lane/shoulder |
| `REV_0139` | `trajectory_03` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Deep tall-building shadow in downtown canyon |
| `REV_0141` | `trajectory_03` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence;overpass_tunnel_or_crossing` | At-grade crosswalk / tunnel-portal boundary with high speed (26.9 m/s); level unclear |
| `REV_0142` | `trajectory_04` | `reference` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict` | 2-lane surface street beside park lawn |
| `REV_0145` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Dense tree canopy west of freeway obscures road |
| `REV_0148` | `trajectory_02` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Deep building shadow along narrow downtown street/alley |
| `REV_0150` | `trajectory_02` | `reference` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict;overpass_tunnel_or_crossing` | Green park lawn/footpath visible at coordinate (suspected tunnel lid; no road visible) |
| `REV_0151` | `trajectory_03` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Deep tall-building shadow in downtown canyon |
| `REV_0154` | `trajectory_04` | `reference` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict` | Surface street/intersection beside parking lot |
| `REV_0157` | `trajectory_01` | `precision` | `service_road` (`medium`) | `ambiguous` | `auto_prior_conflict;auto_service_road` | Narrow N-S urban through-alley between large buildings; confirm public alley |
| `REV_0160` | `trajectory_02` | `precision` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict` | Surface street / parking lot entrance |
| `REV_0163` | `trajectory_03` | `precision` | `ambiguous` (`medium`) | `service_road` | `auto_prior_conflict;medium_visual_confidence` | Downtown surface street/building edge |
| `REV_0168` | `trajectory_01` | `precision` | `ambiguous` (`medium`) | `highway` | `auto_prior_conflict;medium_visual_confidence` | Divided 2-lane roadway next to rail tracks; freeway vs express arterial unclear |
| `REV_0170` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence;overpass_tunnel_or_crossing` | Tree canopy east of freeway; heading East (86 deg) perpendicular to freeway |
| `REV_0173` | `trajectory_03` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence` | Deep building shadow over downtown street |
| `REV_0176` | `trajectory_04` | `precision` | `ambiguous` (`medium`) | `highway` | `auto_prior_conflict;medium_visual_confidence` | Divided corridor beside rail tracks and merge ramp; confirm freeway vs expressway |
| `REV_0178` | `trajectory_01` | `precision` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence;overpass_tunnel_or_crossing` | High-speed point (28.5 m/s) over surface crosswalk at ramp/tunnel portal; level offset |
| `REV_0183` | `trajectory_02` | `reference` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence;ref_prec_disagreement_pair` | Coordinate lands on bright building rooftop in urban canyon |
| `REV_0186` | `trajectory_02` | `precision` | `ambiguous` (`high`) | `highway` | `auto_prior_conflict;ref_prec_disagreement_pair` | Downtown surface street crosswalk at building corner |
| `REV_0187` | `trajectory_02` | `reference` | `service_road` (`medium`) | `ambiguous` | `auto_prior_conflict;auto_service_road;ref_prec_disagreement_pair` | Centered on narrow N-S urban through-alley between buildings; confirm public alley |
| `REV_0188` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence;ref_prec_disagreement_pair` | At crosswalk/junction mouth where narrow N-S alley meets E-W surface street |
| `REV_0190` | `trajectory_03` | `precision` | `ambiguous` (`medium`) | `highway` | `auto_prior_conflict;medium_visual_confidence;ref_prec_disagreement_pair` | Tree-lined downtown street or wide alley; curb details partially obscured |
| `REV_0192` | `trajectory_04` | `precision` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence;ref_prec_disagreement_pair` | Building/sidewalk edge in urban canyon |
| `REV_0193` | `trajectory_04` | `reference` | `ambiguous` (`high`) | `service_road` | `auto_prior_conflict;ref_prec_disagreement_pair` | Surface street beside parking lot |
| `REV_0196` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `highway` | `auto_prior_conflict;low_visual_confidence;ref_prec_disagreement_pair` | Coordinate on glass building roof / deep canyon shadow |
| `REV_0198` | `trajectory_03` | `precision` | `ambiguous` (`medium`) | `highway` | `auto_prior_conflict;medium_visual_confidence;ref_prec_disagreement_pair` | Downtown street/alley edge near intersection |
| `REV_0199` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `service_road` | `auto_prior_conflict;low_visual_confidence;ref_prec_disagreement_pair` | Tree canopy / parking lot perimeter west of surface street |

---

## Priority 2 (`P2_service_road_check`) — Remaining `service_road` Assessments (`11` rows)

| `review_id` | `trajectory_id` | `stream` | `auto_review_label` (`conf`) | `prior_road_class` | `priority_reason` | Why Attention Is Needed (`evidence_notes`) |
|---|---|---|---|---|---|---|
| `REV_0053` | `trajectory_04` | `reference` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between high-rise buildings; confirm public alley via street-level imagery |
| `REV_0062` | `trajectory_03` | `reference` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Through-capable N-S service/access lane bordering parking lot; confirm public access vs parking aisle |
| `REV_0065` | `trajectory_03` | `reference` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |
| `REV_0066` | `trajectory_04` | `reference` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |
| `REV_0068` | `trajectory_03` | `reference` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |
| `REV_0069` | `trajectory_04` | `reference` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |
| `REV_0071` | `trajectory_03` | `reference` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Through-capable N-S service lane bordering parking lot; confirm public service road vs street |
| `REV_0077` | `trajectory_03` | `precision` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |
| `REV_0082` | `trajectory_04` | `precision` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |
| `REV_0083` | `trajectory_04` | `precision` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |
| `REV_0180` | `trajectory_02` | `precision` | `service_road` (`medium`) | `service_road` | `auto_service_road` | Narrow N-S urban through-alley between commercial buildings; confirm public alley |

---

## Priority 3 (`P3_low_conf_or_overpass_tunnel`) — Low Confidence, Overpasses, Tunnels & Crossings (`18` rows)

| `review_id` | `trajectory_id` | `stream` | `auto_review_label` (`conf`) | `prior_road_class` | `priority_reason` | Why Attention Is Needed (`evidence_notes`) |
|---|---|---|---|---|---|---|
| `REV_0028` | `trajectory_02` | `precision` | `highway` (`medium`) | `highway` | `overpass_tunnel_or_crossing;medium_visual_confidence` | Southbound divided freeway lanes past overpass; needs human check due to nearby overpass |
| `REV_0089` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence;overpass_tunnel_or_crossing` | Heading (279 deg) is perpendicular to N-S freeway; possible underground crossing or GNSS anomaly |
| `REV_0105` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Deep tall-building shadow completely obscures roadway |
| `REV_0107` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Tree canopy between freeway and commercial parking obscures road |
| `REV_0113` | `trajectory_01` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence;overpass_tunnel_or_crossing` | Heading (95 deg) perpendicular to N-S freeway deck; possible lower crossing or GNSS error |
| `REV_0118` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Tree shadow on ramp/shoulder edge west of freeway; heading misaligned |
| `REV_0119` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Urban canyon coordinate on building roof/courtyard edge |
| `REV_0121` | `trajectory_03` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Deep tall-building shadow over downtown intersection |
| `REV_0124` | `trajectory_03` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Deep tall-building shadow completely obscures roadway |
| `REV_0129` | `trajectory_04` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Coordinate lands on building rooftop/edge in urban canyon |
| `REV_0131` | `trajectory_01` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Parking lot edge / building shadow |
| `REV_0155` | `trajectory_04` | `reference` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Deep tall-building shadow in downtown canyon |
| `REV_0156` | `trajectory_04` | `reference` | `highway` (`high`) | `highway` | `overpass_tunnel_or_crossing` | Dedicated curved southbound freeway overpass ramp |
| `REV_0158` | `trajectory_01` | `precision` | `highway` (`medium`) | `highway` | `overpass_tunnel_or_crossing;medium_visual_confidence` | Freeway ramp / portal approach curving south into divided highway; confirm portal boundary |
| `REV_0175` | `trajectory_04` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence` | Stationary point on wooded curved ramp/road with misaligned heading (180 deg) |
| `REV_0181` | `trajectory_01` | `reference` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence;ref_prec_disagreement_pair` | Dark shadow on left shoulder/edge of multi-lane freeway; lane vs edge unclear |
| `REV_0184` | `trajectory_02` | `precision` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence;ref_prec_disagreement_pair` | Deep urban canyon shadow over street/sidewalk |
| `REV_0185` | `trajectory_02` | `reference` | `ambiguous` (`low`) | `ambiguous` | `low_visual_confidence;ref_prec_disagreement_pair` | Coordinate lands directly on tall glass building rooftop |

---

## Priority 4 (`P4_medium_conf_or_disagreement`) — Medium Confidence & Ref/Prec Disagreements (`11` rows)

| `review_id` | `trajectory_id` | `stream` | `auto_review_label` (`conf`) | `prior_road_class` | `priority_reason` | Why Attention Is Needed (`evidence_notes`) |
|---|---|---|---|---|---|---|
| `REV_0032` | `trajectory_04` | `precision` | `highway` (`medium`) | `highway` | `medium_visual_confidence` | Curved controlled-access freeway/ramp transition deck; confirm ramp vs expressway |
| `REV_0088` | `trajectory_01` | `reference` | `ambiguous` (`medium`) | `ambiguous` | `medium_visual_confidence` | Tree-shaded narrow lane behind houses/parking lot; residential street vs alley unclear |
| `REV_0095` | `trajectory_02` | `reference` | `ambiguous` (`medium`) | `ambiguous` | `medium_visual_confidence` | Urban side street / construction-adjacent access lane; function unclear |
| `REV_0112` | `trajectory_01` | `precision` | `ambiguous` (`medium`) | `ambiguous` | `medium_visual_confidence` | Local residential lane / private driveway junction |
| `REV_0182` | `trajectory_01` | `precision` | `highway` (`high`) | `highway` | `ref_prec_disagreement_pair` | On visible southeast-bound multi-lane divided freeway lane |
| `REV_0189` | `trajectory_03` | `reference` | `ambiguous` (`medium`) | `ambiguous` | `medium_visual_confidence;ref_prec_disagreement_pair` | Tree-lined downtown street or wide alley; curb details partially obscured |
| `REV_0191` | `trajectory_04` | `reference` | `ambiguous` (`medium`) | `ambiguous` | `medium_visual_confidence;ref_prec_disagreement_pair` | Downtown street/sidewalk edge beside large buildings |
| `REV_0194` | `trajectory_04` | `precision` | `ambiguous` (`high`) | `ambiguous` | `ref_prec_disagreement_pair` | Surface street / parking lot edge |
| `REV_0195` | `trajectory_02` | `reference` | `ambiguous` (`high`) | `ambiguous` | `ref_prec_disagreement_pair` | Surface street / commercial driveway crosswalk |
| `REV_0197` | `trajectory_03` | `reference` | `ambiguous` (`medium`) | `ambiguous` | `medium_visual_confidence;ref_prec_disagreement_pair` | Downtown street/alley edge near intersection |
| `REV_0200` | `trajectory_04` | `precision` | `ambiguous` (`high`) | `ambiguous` | `ref_prec_disagreement_pair` | Surface street / parking entrance east of trees |

