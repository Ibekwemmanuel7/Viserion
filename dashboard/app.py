"""Viserion research dashboard. Run from the repository root."""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from viserion import Viserion, predict
from viserion.portable import MODEL, REQUIRED, persistent
from viserion.infrastructure import triage
from viserion.first_visit import annotate
from viserion.features import COLUMNS, aligned_rows, decisions, normalize, transform

CLASS_NAMES = ("Low confidence", "Wildfire candidate", "Potential static source")

st.set_page_config(page_title="Viserion | Thermal observations", layout="wide")
st.title("Viserion")
st.caption("VIIRS thermal anomaly research · Western United States · 2018–2025 and May–October 2026 samples")
st.warning("Research only. Reference labels include recurring-source proxies. Unsuitable for emergency decisions.")
seasons, primary, visit, expanded, industrial, audit, screen, emissions, local, cold, weather_tab = st.tabs(["Original validation", "MODIS screening", "First visit", "Infrastructure", "Repeat audit", "Earlier studies", "Legacy classification", "Industrial records", "Local fire reports", "Unseen sites", "BB-POP weather"])


@st.cache_resource
def load_model(path, modified):
    return Viserion.from_checkpoint(path)


with primary:
    st.subheader("MODIS ensemble · Screen a season or overpass")
    st.info("The cutoff is 0.27 for most sites and 0.995 near historically persistent sites. Real fires can occur close to these sites. Review both sides of the cutoff.")
    st.write("Supply complete S-NPP granules within 32–49° N and 125–109° W. The model counts nearby detections within each granule. A filtered subset changes its scores.")
    st.caption("Use 2019 MODIS IGBP codes 1–17, temperatures in K, power in MW and angles in degrees. Scores are ranking values, not probabilities.")
    st.caption("For repeat screening add a UTC date column and include earlier complete granules from the same year. Omit date for the fixed historical lookup only. Retain the baseline flag and inspect the repeat queue.")
    st.download_button("Download input template", pd.DataFrame(columns=["date",*REQUIRED]).to_csv(index=False), "viserion_overpass.csv")
    source = st.file_uploader("VIIRS detections with MODIS context",type=["csv","parquet"],key="portable")
    if st.button("Score complete granules",disabled=source is None,type="primary"):
        try:
            frame = (pd.read_csv(source) if source.name.lower().endswith(".csv") else pd.read_parquet(source))
            rule = json.loads((MODEL/"policy.json").read_text())
            if "date" in frame and frame.date.isna().all():
                frame = frame.drop(columns="date")
            if "date" not in frame:
                st.info("No dates supplied. Within-season repeat checks are disabled.")
            results = triage(frame)
            st.metric("Candidates retained by viewing angle",int(results.angle_restored.sum()))
            frame[results.columns] = results
            advisory = annotate(frame)
            frame[advisory.columns] = advisory
            st.caption(f"{int(frame.industrial_advisory.sum()):,} industrial advisories, including {int((frame.industrial_advisory & frame.candidate).sum()):,} in the priority queue. An advisory plus weak daytime contrast can route a candidate to review.")
            frame["near_historical_site"] = persistent(frame,rule["persistent_cells"])
            frame["cutoff"] = np.where(frame.near_historical_site,rule["persistent_cutoff"],rule["cutoff"])
            for col,title,count in zip(st.columns(4),["Original candidates","Priority queue","Repeat review","Built-up review"],
                                       [frame.baseline.sum(),frame.candidate.sum(),frame.repeat_review.sum(),frame.infrastructure_review.sum()]):
                col.metric(title,f"{count:,}")
            st.metric("Weak daytime contrast reviews",int(results.contrast_review.sum()))
            st.caption(f"Solar advisories {int(results.solar_advisory.sum())} · weak signals near emitters {int(results.small_source_review.sum())} · nighttime signals returned to priority {int(results.night_restored.sum())}")
            st.caption(f"{int(results.emissions_review.sum())} reviews added by the emissions inventory and {int(results.facility_review.sum())} by nighttime facility screening. Review reasons and distance in meters are in the export.")
            st.warning("Inspect both review queues. A built-up location can contain a real wildfire.")
            if frame.infrastructure_review.any():
                with st.expander("Inspect built-up detections",expanded=True):
                    st.dataframe(frame[frame.infrastructure_review],hide_index=True)
            if frame.repeat_review.any():
                with st.expander("Inspect repeat detections"):
                    st.dataframe(frame[frame.repeat_review],hide_index=True)
            st.caption("Candidate counts are individual pixels. Below-threshold detections can still be real fires.")
            st.dataframe(frame.sort_values("score",ascending=False),hide_index=True)
            st.download_button("Download scores",frame.to_csv(index=False),"viserion_ensemble.csv",on_click="ignore")
        except Exception as exc:
            st.error(f"Scoring stopped. {exc}")

with seasons:
    report = json.loads((ROOT/"docs/holdout.json").read_text())
    st.subheader("Later seasons · Dated WFIGS comparison")
    year,area = st.columns([1,2])
    selected = year.selectbox("Fire season",["2025","2024"])
    areas = {"all":"All observations","reserved_blocks":"Reserved 100 km blocks",
             "new_cells":"500 m cells absent in 2021–2023",
             "reserved_without_history":"Reserved blocks away from persistent sites"}
    region = area.selectbox("Geographic subset",list(areas),format_func=areas.get)
    record = report[selected]
    stats = record[region]
    st.caption(f"Season totals · {record['granules']:,} acquisitions · {record['rows']:,} detections · {record['unresolved']:,} unresolved and excluded from reference metrics")
    with st.expander(f"Catalog gaps · {len(record['missing_catalog_days'])} dates"):
        st.write(", ".join(record["missing_catalog_days"]))
        st.caption("No matching acquisition was returned by NASA for these dates. Fire activity is unknown.")
    m = stats["ensemble"]
    c = stats["control"]
    for col,key,title in zip(st.columns(2),["events_detected","first_day_detected"],["Incidents identified","First observed day"]):
        col.metric(title,f"{m[key]:,} / {m['events']:,}",f"{m[key]-c[key]:+} vs control")
    for col,key,title in zip(st.columns(2),["wildfire_recall","recurring_recall"],["Wildfire row recall","Recurring proxy recall"]):
        col.metric(title,f"{m[key]:.2%}",f"{100*(m[key]-c[key]):+.2f} pp vs control")
    if region in ("new_cells","reserved_without_history"):
        st.warning("The ensemble catches more wildfire incidents here but rejects fewer recurring proxies than the control. Review these candidates manually.")
    else:
        st.caption("Check the new-cell subset before extrapolating to unfamiliar locations. Recurrent-source screening is weaker there.")
    st.caption("Control uses one row-weighted MODIS tree ensemble at 0.50. The full policy combines three models and uses geographic history. Subset counts include only incidents observed in the selected subset.")
    st.dataframe(pd.DataFrame([{"Method":name,"Wildfire rows":r["wildfire_rows"],
        "Recurring rows":r["recurring_rows"],"Recurring rows flagged":r["recurring_alerts"]}
        for name,r in stats.items()]),hide_index=True)
    st.info("First day means the first eligible VIIRS observation date within the subset. WFIGS perimeters do not identify the ignition time. Recurring sites outside mapped perimeters are proxy negatives, not confirmed industrial sources.")
    st.download_button("Download evaluation JSON",json.dumps(report,indent=2),"viserion_holdout.json")


with visit:
    st.subheader("First visit · Industrial context")
    st.write("Score complete overpasses without prior detections, dates or facility coordinates. This classifier compares thermal and neighborhood patterns with static 2019 MODIS land cover. It cannot identify the cause of a heat source.")
    st.warning("An industrial advisory can coincide with a wildfire. Inspect the contrast review queue. The rule also requires low power, weak daytime contrast and built-up context.")
    st.download_button("Download first-visit template",pd.DataFrame(columns=REQUIRED).to_csv(index=False),"first_visit.csv")
    upload = st.file_uploader("Single-visit measurements",type=["parquet","csv"],key="visit")
    if st.button("Assess industrial context",disabled=upload is None):
        try:
            observations = pd.read_csv(upload) if upload.name.lower().endswith(".csv") else pd.read_parquet(upload)
            observations = observations.reset_index(drop=True)
            marks = annotate(observations).join(triage(observations,single=True))
            st.metric("Candidates retained by viewing angle",int(marks.angle_restored.sum()))
            st.metric("Weak daytime contrast reviews",int(marks.contrast_review.sum()))
            st.caption(f"Solar advisories {int(marks.solar_advisory.sum())} · weak signals near emitters {int(marks.small_source_review.sum())} · nighttime signals returned to priority {int(marks.night_restored.sum())}")
            st.caption(f"{int(marks.emissions_review.sum())} reviews near emissions sources and {int(marks.facility_review.sum())} nighttime facility reviews. The export retains every observation.")
            st.metric("Built-up review",int(marks.infrastructure_review.sum()))
            st.caption("Previous candidate uses the single-overpass cutoff of 0.27. Candidate excludes built-up review. All rows remain in the export.")
            observations[marks.columns] = marks
            st.metric("Industrial advisories",f"{int(marks.industrial_advisory.sum()):,} / {len(marks):,}")
            st.dataframe(observations.sort_values("industrial_score",ascending=False),hide_index=True)
            st.download_button("Download advisory results",observations.to_csv(index=False),"first_visit_scores.csv",on_click="ignore")
        except Exception as exc:
            st.error(f"Unable to score these observations. {exc}")
    st.subheader("Facilities excluded from fitting · 2024–25")
    report = json.loads((ROOT/"docs/first_visit.json").read_text())
    st.caption("Each model excludes its assigned 100 km blocks and a 2 km buffer. The EPA inventory supplies labels for other regions. A match establishes proximity only.")
    distance = st.select_slider("Unique EPA match radius in meters",[375,500,750],value=500,key="visit_distance")
    data = report[str(distance)]
    table = []
    for key,title in [("first","First qualifying overpass"),("no_earlier_match","First overpass · no 2018–23 match"),("all","All qualifying overpasses")]:
        a = data[key]
        table.append({"Scope":title,"Facilities":a["sites"],"Advised facilities":a["sites_flagged"],
                      "Nearby rows":a["rows"],"Advised rows":a["review_rows"],
                      "Priority flags":a["priority_rows"],"Flags annotated":a["priority_annotated"]})
    st.dataframe(pd.DataFrame(table),hide_index=True)
    st.write(f"First-overpass sites advised: {data['first']['sites_flagged']} vs {data['comparator_first_sites']} using the previous ranking. With no earlier match: {data['no_earlier_match']['sites_flagged']} vs {data['comparator_novel_sites']}.")
    st.caption("This retrospective comparison matches 624 wildfire annotations for each ranking. Advisories are not removed false alarms.")
    st.caption("A facility counts once if any matching observation was advised. The no-earlier-match subset is small. Scores are rankings, not calibrated probabilities.")
    for yr in ("2024","2025"):
        a=report[yr]
        st.write(f"{yr} · {a['wildfire_review']:,} wildfire-associated rows received industrial advisories. Suppressing all advisories would lose {a['before']['events_detected']-a['if_vetoed']['events_detected']} incident hits.")
    st.download_button("Download first-visit evaluation",json.dumps(report,indent=2),"first_visit.json")

with expanded:
    st.info("This tab preserves the prior infrastructure study. See Industrial records for the current screening results.")
    st.subheader("Independent checks on unresolved detections")
    cases = json.loads((ROOT/"docs/heat_audit.json").read_text())
    original = [r for r in cases if r["original"]]
    linked = [r for r in original if r["reports"]]
    for col, title, value in zip(st.columns(3), ["Original cases", "NOAA-20/21 heat matches", "Wildfire report matches"],
                                 [len(original), sum(bool(r["heat"]) for r in original), len(linked)]):
        col.metric(title, value)
    st.warning("Four cases matched wildfire reports within 1 km and one hour. All four return to priority. NOAA-20/21 heat within 750 m and three hours supports a thermal signal. Its cause can remain unknown.")
    st.caption("One case has both types of evidence. A missing match is inconclusive. WFIGS points and perimeter labels share a reporting system.")
    subset = st.radio("Evidence sample", ["Original 36", "Revised review", "Wildfire report matches"], horizontal=True)
    selected = {"Original 36":original, "Revised review":[r for r in cases if r["revised"]],
                "Wildfire report matches":linked}[subset]
    table = pd.DataFrame([{"UTC":r["utc"],"Latitude":r["latitude"],"Longitude":r["longitude"],
        "Reported fire":", ".join(a["name"] for a in r["reports"]) or "No close match",
        "NOAA-20 pixels":sum(h["granule"].startswith("VJ1") for h in r["heat"]),
        "NOAA-21 pixels":sum(h["granule"].startswith("VJ2") for h in r["heat"]),"Revised routing":"Review" if r["revised"] else "Priority"}
        for r in selected])
    st.dataframe(table,hide_index=True)
    st.caption("Revised review includes unresolved rows from either workflow. Some rows only qualify in the history-free workflow.")
    st.download_button("Download evidence for both versions",json.dumps(cases,indent=2),"heat_audit.json")
    st.subheader("First-overpass screening near registered facilities")
    st.write("The additional 1,115 locations come from EPA TRI and EIA records. Neither registry enters the screening rule. These are matches by proximity, not confirmed causes of heat.")
    summary = json.loads((ROOT/"docs/revised.json").read_text())
    cols = st.columns(3)
    for col,label,key in zip(cols,["Original EPA","Additional TRI","Additional EIA"],["GHGRP","TRI","EIA"]):
        col.metric(label,f"{summary['sites'][key]:,}")
    source_label = st.radio("Facility cohort",["additional","TRI","EIA","GHGRP","all"],horizontal=True,
        format_func=lambda key:{"additional":"New facilities","all":"Combined"}.get(key,key))
    radius_m = st.select_slider("Facility distance (meters)",[375,500,750],value=500)
    mode = st.radio("Workflow",["single","priority"],horizontal=True,
        format_func=lambda k: "No thermal history" if k=="single" else "Existing priority queue")
    cohort = summary[str(radius_m)][source_label]
    rows = []
    for key,label in [("first","First qualifying overpass"),("no_earlier","First with no 2018–23 match"),("all","All visits")]:
        group = cohort[key]
        m = group[mode]
        rows.append({"Scope":label,"Sites":group["sites"],"Rows":group["rows"],
                     "Without screening":m["before"],"Previous":m["legacy"],"Revised":m["after"],
                     "Sites previously flagged":m["sites_legacy"],"Sites flagged after":m["sites_after"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.subheader("Wildfire checks · 2024–25")
    for yr in ("2024","2025"):
        record = summary[yr]
        prefix = "single_" if mode=="single" else ""
        b,a = record[prefix+"legacy"],record[prefix+"after"]
        st.write(f"{yr} · Incident hits {b['events_detected']} → {a['events_detected']} of {a['events']}. First-day hits {b['first_day_detected']} → {a['first_day_detected']}.")
    st.warning("The 2024–25 results informed rule changes. In the revised standard queue, 26 of 27 diversions have unresolved labels. Review every diversion.")
    july = json.loads((ROOT/"docs/july_sample.json").read_text())
    st.subheader("Separate July 2026 check")
    old, new = july[mode]["legacy"], july[mode]["revised"]
    st.write(f"{len(july['dates'])} dates with detections · {july['rows']:,} rows. Incident hits {old['events_detected']} → {new['events_detected']} of {new['events']}. First-day hits {old['first_day_detected']} → {new['first_day_detected']}.")
    month = july["first_in_month"][mode]
    st.write(f"First July flags within 500 m of a facility {month['legacy']} → {month['after']}. Recurring-source proxy alerts {old['recurring_alerts']} → {new['recurring_alerts']}.")
    st.caption("No detections in the input table for July 11–16. July-only history. First sighting in this month does not establish a new location. The incident denominator requires a satellite match.")
    st.caption("Built fractions combine 10 m class-50 pixels over local windows. © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium")
    st.download_button("Download infrastructure evaluation",json.dumps(summary,indent=2),"revised.json")


with industrial:
    evidence = json.loads((ROOT/"docs/industrial.json").read_text())
    st.subheader("Repeat review · 2024–2025 replay")
    st.write("The screening rule preserves original flags and separates isolated repeat detections for review. It cannot improve screening on a first visit without historical information.")
    st.warning("301 wildfire-associated observations entered review. Incident and first-day detection totals stayed unchanged. Historical replay cannot guarantee future performance.")
    subset = st.radio("Location history",["unseen","absent_2018_23","all"],
        format_func={"unseen":"Absent in 2021–23","absent_2018_23":"Absent in 2018–23 and away from prior sites","all":"All locations"}.get)
    rows = []
    for y in ("2024","2025"):
        a = evidence[y][subset]
        rows.append({"Season":y,"Recurring proxies":a["recurring"],"Original flags":a["before"],
                     "Priority flags":a["after"],"Moved to review":a["before"]-a["after"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.subheader("Independent facility check")
    st.markdown("[EPA reporting inventory](https://www.epa.gov/ghgreporting/data-sets) · 497 point emitters. Only unique facility matches outside buffered wildfire perimeters count. Proximity cannot establish the cause of a thermal signal.")
    radius = st.select_slider("Facility match radius (m)",[375,500,750],value=500)
    rows = []
    for y in ("2024","2025"):
        a = evidence[y][str(radius)][subset]
        rows.append({"Season":y,"Facilities":a["sites"],"Nearby observations":a["rows"],
                     "Original flags":a["before"],"Priority flags":a["after"],"Facilities changed":a["sites_changed"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.caption("At 500 m the 30 matches in cells absent in 2021–23 showed no reduction in flags. Different radii can exclude ambiguous matches.")
    st.download_button("Download industrial replay",json.dumps(evidence,indent=2),"industrial.json")

with audit:
    st.subheader("Dated WFIGS comparison · 2023")
    evidence = json.loads((ROOT / "docs/wfigs_results.json").read_text())
    metrics = evidence["test_2023"]
    st.write("The binary model trained on 2021 observations and used 2022 for calibration. The 2023 comparison covers dated wildfire associations and recurring sites outside buffered perimeters.")
    st.caption("23,813 unresolved rows were excluded. The 404 incidents are those with eligible detections. Recurrence does not establish an industrial source.")
    rows = []
    for key, label in [("model","Retrained binary"), ("original","Original three-class"), ("source_rule","Historical labels")]:
        m = metrics[key]
        rows.append({"Model":label,"Wildfire recall":f"{m['wildfire_recall']:.2%}",
            "Recurrence recall":f"{m['recurring_recall']:.2%}",
            "First observed day":f"{m['first_day_detected']} / {m['events']}",
            "Abstentions":m["abstentions"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Run python -m viserion.binary for the new model. The upload tab retains the legacy classifier.")
    st.subheader("Agreement with historical labels")
    d = json.loads((ROOT / "docs/cache_audit.json").read_text(encoding="utf-8-sig"))
    names = {"rule":"Threshold rule", "thermal":"Thermal tree ensemble",
             "thermal_surface":"Thermal + surface tree ensemble"}
    table = {}
    for key, name in names.items():
        m = d[key]["metrics"]
        table[name] = [m["accuracy"], m["1"]["recall"], m["2"]["precision"], m["2"]["recall"]]
    st.dataframe(pd.DataFrame.from_dict(table, orient="index", columns=[
        "Accuracy","Wildfire recall","Static precision","Static recall"]).style.format("{:.2%}"))
    choice = st.selectbox("Inspect confusion matrix", list(names), format_func=names.get)
    st.caption("Rows are historical labels. Columns are predictions on 76,084 validation observations.")
    st.dataframe(pd.DataFrame(d[choice]["confusion"], index=CLASS_NAMES, columns=CLASS_NAMES))
    st.caption("Every class-zero source row had confidence code 7. These are unverified detections. 15 of 20 surface features were constant. Historical auxiliary targets were scaled incorrectly. See docs/MODEL_CARD.md.")

with screen:
    model_path = Path(os.getenv("MODEL_PATH", ROOT / "models/firesight_pinn_best.pt"))
    scaler_path = Path(os.getenv("SCALERS_PATH", ROOT / "data/scalers/feature_scalers_v2.json"))
    ready = model_path.is_file() and scaler_path.is_file()
    if not ready:
        st.info("Inference disabled. Configure MODEL_PATH and SCALERS_PATH with a matching local checkpoint and scaler file.")
    st.write("Upload raw features and corresponding VIIRS neighborhoods. Each observation must have a unique acquisition-specific ID.")
    st.download_button("Download feature template", pd.DataFrame(columns=["observation_id", *COLUMNS]).to_csv(index=False), "viserion.csv")
    features = st.file_uploader("Raw features", type=["csv","parquet"])
    images = st.file_uploader("NPZ with observation_id strings and raw patches (N × 4 × 32 × 32)", type=["npz"])
    wf = st.slider("Minimum wildfire score", .50, .99, .50)
    fa = st.slider("Minimum static-source score", .50, .99, .50)
    st.caption("A winning wildfire or static-source score below its threshold becomes Unresolved. Changing a threshold requires rerunning classification.")
    if st.button("Legacy classification", disabled=not (ready and features and images)):
        try:
            frame = (pd.read_csv(features, dtype={"observation_id":str}) if features.name.lower().endswith(".csv")
                     else pd.read_parquet(features))
            with zipfile.ZipFile(images) as z:
                if sum(v.file_size for v in z.infolist()) > 256 * 1024**2:
                    raise ValueError("Split the patch archive into batches below 256 MiB uncompressed")
            images.seek(0)
            with np.load(images, allow_pickle=False) as z:
                frame = aligned_rows(z["observation_id"], frame)
                patches = z["patches"]
            if patches.shape != (len(frame),4,32,32):
                raise ValueError("Mismatch between identifiers and patches")
            scalers = json.loads(scaler_path.read_text(encoding="utf-8-sig"))
            model = load_model(str(model_path), model_path.stat().st_mtime_ns)
            if model.scaler_sha256:
                if hashlib.sha256(scaler_path.read_bytes()).hexdigest() != model.scaler_sha256:
                    raise ValueError("The scalers do not match this checkpoint")
            else:
                st.warning("Legacy weights have no scaler fingerprint. Verify the scaler version manually.")
            scores = []
            for start in range(0, len(frame), 256):
                sl = slice(start, start+256)
                _, p, _ = predict(model, normalize(patches[sl]), *transform(frame.iloc[sl], scalers))
                scores.append(p)
            probs = np.concatenate(scores)
            result = pd.DataFrame(probs, columns=CLASS_NAMES)
            result.insert(0, "observation_id", frame.observation_id)
            result["decision"] = np.array([*CLASS_NAMES,"Unresolved"])[decisions(probs,wf,fa)]
            st.bar_chart(result.decision.value_counts())
            if {"latitude","longitude"} <= set(frame):
                st.map(frame[["latitude","longitude"]])
            st.dataframe(result)
            st.download_button("Download research scores", result.to_csv(index=False), "viserion_scores.csv", on_click="ignore")
        except Exception as exc:
            st.error(f"Classification stopped. {exc}")

with emissions:
    st.caption("Earlier comparison. See Local fire reports for the expanded registry and latest screening.")
    st.subheader("First visits at facilities without earlier archive matches")
    unseen = json.loads((ROOT/"docs/unseen.json").read_text())
    st.caption("No thermal observation within 500 m in the available 2018–25 archive. Facilities can be known to the static inventory. First visit means the first qualifying granule in each selected period.")
    path = st.radio("Current screening comparison",["single","priority"],horizontal=True,
                    format_func=lambda v:"No thermal history" if v=="single" else "Standard priority")
    groups = []
    for key,title in [("early","May–June · separate check"),("previous","July–October · development"),("full","May–October · combined")]:
        cohort = unseen[key]["unseen"]
        groups.append({"2026 window":title,"Facilities":cohort["sites"],"Rows":cohort["rows"],
                       "Previous flags":cohort[path]["before"],"Current flags":cohort[path]["after"]})
    st.dataframe(pd.DataFrame(groups),hide_index=True)
    st.warning("One weak nighttime detection near a refinery moved to review. Its cause is unresolved. May–June had no flags in this cohort. The data cannot establish a true false-alarm reduction.")
    st.write("Wildfire and recurring-source checks")
    rows = []
    for period in ("May-Jun","July","Aug-Oct","2024","2025"):
        rec = unseen[period][path]
        old,new = rec["before"],rec["after"]
        rows.append({"Window":period+" 2026" if period[0].isalpha() else period,
                     "Associated incidents":new["events"],"Previous hits":old["events_detected"],
                     "Current hits":new["events_detected"],"Added reviews":rec["added"],
                     "Unresolved":rec["unresolved"],"Wildfire rows diverted":rec["fires"],
                     "Recurring flags before":old["recurring_alerts"],"Recurring flags now":new["recurring_alerts"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.caption("Separate windows may share incidents. Each window resets within-season history. Inspect facility_review rows in both upload exports.")
    st.download_button("Download unseen-facility results",json.dumps(unseen,indent=2),"unseen.json")
    st.subheader("Satellite checks for the nine remaining cases")
    scans = json.loads((ROOT/"docs/goes.json").read_text())
    modis = json.loads((ROOT/"docs/modis_checks.json").read_text())
    details = [{"UTC":r["utc"],"Latitude":r["latitude"],"Longitude":r["longitude"],
                "GOES scans":len(r["scans"]),"GOES matches":sum(len(v["hits"]) for v in r["scans"]),
                "MODIS files":len(m["files"]),"MODIS matches":len(m["hits"])} for r,m in zip(scans,modis)]
    st.dataframe(pd.DataFrame(details),hide_index=True)
    st.caption("GOES-18 within 4 km and 30 minutes. Terra and Aqua within 1.5 km using granules overlapping a four-hour window on either side. All nine causes remain unresolved.")
    st.download_button("Download satellite evidence",json.dumps(dict(goes=scans,modis=modis),indent=2),"satellite_checks.json")
    st.subheader("Earlier industrial records for 21 detections")
    evidence = json.loads((ROOT/"docs/records.json").read_text())
    cases = evidence["rows"]
    matched = sum(bool(r["matches"]) for r in cases)
    operating = sum(any(h.get("monthly_mwh",0)>0 for h in r["matches"]) for r in cases)
    for col,label,value in zip(st.columns(3),["Cases examined","Nearby records","Generation in same month"],
                                [len(cases),matched,operating]):
        col.metric(label,value)
    st.warning("The records establish location or monthly activity. None establishes what caused the heat at the overpass time. Missing records are inconclusive.")
    evidence_rows = []
    for case in cases:
        for hit in case["matches"] or [{}]:
            evidence_rows.append({"UTC":case["utc"],"Latitude":case["latitude"],"Longitude":case["longitude"],
                "Source":hit.get("source","No match"),"Record":str(hit.get("id","")),
                "Site or sector":hit.get("name",hit.get("sector","")),"Distance (m)":hit.get("meters"),
                "Monthly MWh":hit.get("monthly_mwh")})
    st.dataframe(pd.DataFrame(evidence_rows),hide_index=True)
    st.caption("Each case can have several records. Point matches use 500 m. Solar polygons show zero for a point inside the mapped array. Monthly generation comes from EIA-923.")
    st.download_button("Download industrial evidence",json.dumps(evidence,indent=2),"records.json")
    st.subheader("Earlier comparison using 2020 emissions locations")
    data = json.loads((ROOT/"docs/emissions.json").read_text())
    workflow = st.radio("Screening path",["single","priority"],horizontal=True,key="emissions_path",
        format_func=lambda v:"No thermal history" if v=="single" else "Standard priority")
    period = st.radio("Evaluation window",["Aug-Oct","July","2025","2024"],horizontal=True,
        format_func=lambda v:v+" 2026" if v in ("July","Aug-Oct") else v)
    sample = data[period]
    metrics = sample[workflow]
    st.write(f"{sample['rows']:,} rows across {len(sample['dates'])} dates. {metrics['added']} added reviews include {metrics['unresolved']} unresolved rows and {metrics['fires']} wildfire reference rows.")
    change = []
    for key,label in [("events_detected","Wildfire incidents detected"),("first_day_detected","First observed day hits"),("recurring_alerts","Recurring-source flags")]:
        change.append({"Measure":label,"Previous":metrics["before"][key],"Current":metrics["after"][key]})
    for key,label in [("first_registry","First facility flags"),("first_recurring","First recurring-cell flags")]:
        m = sample[key][workflow]
        change.append({"Measure":label,"Previous":m["before"],"Current":m["after"]})
    st.dataframe(pd.DataFrame(change),hide_index=True)
    st.caption(f"{metrics['after']['events']} incidents had satellite associations. Each window starts a separate history. Facility records may overlap the static map. Recurrence and proximity are proxies for false alarms.")
    st.write("First qualifying visits across July–October 2026")
    st.dataframe(pd.DataFrame([{"Cohort":label,"Facilities":data["2026"][key]["sites"],
        "Previous":data["2026"][key][workflow]["before"],"Current":data["2026"][key][workflow]["after"]}
        for key,label in [("all","All matches"),("no_earlier","No 2018–25 archive match")]]),hide_index=True)
    st.download_button("Download paired screening results",json.dumps(data,indent=2),"emissions.json")

with local:
    st.subheader("Local fire reports near nine unresolved observations")
    reports = json.loads((ROOT/"docs/local_replay.json").read_text())
    validation = json.loads((ROOT/"docs/solar.json").read_text())
    cols = st.columns(3)
    cols[0].metric("Reports linked",sum(bool(r["report"]) for r in reports))
    cols[1].metric("No close report",sum(not r["report"] for r in reports))
    cols[2].metric("Evaluation facilities","4,500")
    st.write("Three grass fires and one building fire were reported near the observations. Times are alarm minutes relative to the satellite granule start. Negative values mean earlier alarms.")
    rows = []
    for r in reports:
        hit = r["report"] or {}
        rows.append({"UTC":r["utc"],"Latitude":r["latitude"],"Longitude":r["longitude"],
                     "Department":hit.get("department","No close match"),
                     "Fire": {"143":"Grass","111":"Building"}.get(hit.get("type"),"Unresolved"),
                     "Minutes":hit.get("minutes"),"Approx. meters":hit.get("meters"),
                     "Location basis":hit.get("method",""),
                     "Now":"Priority" if r["priority"]["candidate"] else "Review"})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.write("All four report-linked detections now stay in priority. Two were previously diverted at night.")
    st.caption("NFIRS coverage varies by department. Street geometry and timing support possible associations. They cannot establish the exact heat source.")
    st.download_button("Download local report matches",json.dumps(reports,indent=2),"local_calls.json")
    st.subheader("Expanded evaluation registry")
    st.write("2,888 additional sites came from the 2023 National Emissions Inventory. 2,599 had no earlier archive match. Only sites with a qualifying 2026 observation enter the comparison.")
    track = st.radio("Decision path",["single","priority"],horizontal=True,
                     format_func=lambda v:"No thermal history" if v=="single" else "Standard priority")
    rows = []
    for key,label in [("all","All matched facilities"),("unseen","No 2018–25 match"),("added","Additional facilities"),("added_unseen","Additional with no earlier match")]:
        c = validation["full"][key]
        rows.append({"May–October 2026":label,"Sites":c["sites"],"Rows":c["rows"],
                     "Prior flags":c[track]["before"],"Current flags":c[track]["after"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.caption("These are first-overpass flags near registry points. Sites may also appear in older inventories. Neither a match nor an unconfirmed detection proves a false alarm.")
    st.subheader("Wildfire checks and review workload")
    rows = []
    for k in ("May-Jun","July","Aug-Oct","2024","2025"):
        m=validation[k][track]
        rows.append({"Window":k+" 2026" if k[0].isalpha() else k,"Incident total":m["after"]["events"],
                     "Prior hits":m["before"]["events_detected"],"Current hits":m["after"]["events_detected"],
                     "Recurring flags before":m["before"]["recurring_alerts"],"Recurring flags now":m["after"]["recurring_alerts"],
                     "New reviews":m["added"],"Returned to priority":m["restored"],"Wildfire rows moved to review":m["fires"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.caption("Solar overlap is advisory only. The new rule uses 2020 emissions sites. Nighttime signals scoring at least 0.60 far from mapped emitters stay in priority. Recurrence is a proxy and can include actual fires.")
    st.warning("Review every diversion. Historical data informed these rules. Windows can share incidents.")
    st.download_button("Download expanded evaluation",json.dumps(validation,indent=2),"solar.json")
    st.download_button("Download added sites and history status",(ROOT/"docs/site_cohort.csv").read_bytes(),"site_cohort.csv")

with cold:
    st.subheader("First visits away from mapped facilities")
    st.write("The stricter comparison excludes sites within 1 km of the static emitter inventories and those inside mapped solar arrays. The archive check uses available 2018–25 observations.")
    sensor = st.radio("Satellite",["S-NPP","NOAA-20"],horizontal=True)
    track = st.radio("Queue",["single","priority"],key="cold_mode",horizontal=True,
                     format_func=lambda x:"No thermal history" if x=="single" else "Standard priority")
    product = "VNP14IMG" if sensor=="S-NPP" else "VJ114IMG"
    st.subheader("2025 coverage of 803 facilities")
    window = st.radio("2025 study",["paired","annual"],horizontal=True,
                      format_func=lambda x:"New dates on both satellites" if x=="paired" else "Full calendar year")
    folder = ROOT/"docs/coverage"
    key = window+"_"+product
    annual = json.loads((folder/f"{key}.json").read_text())
    summary = annual[track]
    sites_file = folder/f"{key}_sites.csv"
    sites = pd.read_csv(sites_file,dtype={"id":str})
    if window=="paired":
        st.caption("January through April and November through December were unused when selecting the 803 locations. The screening rules stayed fixed.")
    else:
        st.caption("The annual replay includes the paired months. May through October S-NPP data helped select this cohort. The two windows overlap.")
    a,b,c = st.columns(3)
    a.metric("Sites within a footprint",f"{int(sites.footprint_days.gt(0).sum())} / 803")
    b.metric("Sites with heat within 500 m",int(sites.rows_500m.gt(0).sum()))
    c.metric("Unique sites outside fire buffers",summary["target_first"]["sites"])
    st.caption(f"{annual['granules']:,} granules | {annual['rows']:,} regional detections | {sites.footprint_days.min()} to {sites.footprint_days.max()} nominal footprint days per site. Clouds and missing pixels can obscure a site.")
    st.dataframe(pd.DataFrame([{"First qualifying granule":title,"Sites":summary[k]["sites"],
        "Rows":summary[k]["rows"],"Initial flags":summary[k]["before"],"Screened flags":summary[k]["after"]}
        for k,title in [("target_first","803 fixed locations"),("target_recurring","Fixed locations with recurring heat"),
                        ("all_first","Full registry"),("recurring_first","Full registry with recurring heat")]]),hide_index=True)
    st.warning("A site with no detection or no initial flag cannot demonstrate false-alarm rejection. Nearby heat can come from a real fire.")
    with st.expander("Explore nearby detections and download locations"):
        radius = st.select_slider("Search radius in metres",[500,1000,2000,5000],value=5000)
        sites["Nearby heat"] = np.where(sites[f"rows_{radius}m"].gt(0),"Detected","None")
        st.caption(f"{int(sites[f'rows_{radius}m'].gt(0).sum())} locations within {radius:,} m of a detection. Larger radii are for context only. Matching stays at 500 m.")
        st.scatter_chart(sites,x="longitude",y="latitude",color="Nearby heat")
        st.dataframe(sites[sites[f"rows_{radius}m"].gt(0)],hide_index=True)
        st.download_button("Download all 803 locations",sites_file.read_bytes(),sites_file.name)
        st.download_button("Download first visits without history for 2025",(folder/f"{key}_first.csv").read_bytes(),f"{key}_first.csv")
    st.dataframe(pd.DataFrame([{"Regional comparison":label,"Recurring flags":summary[k]["recurring_alerts"],
        "Incident hits":summary[k]["events_detected"],"Matched incidents":summary[k]["events"],
        "First-day hits":summary[k]["first_day_detected"],"Wildfire recall":f"{summary[k]['wildfire_recall']:.3%}"}
        for k,label in [("before","Initial"),("after","Screened")]]),hide_index=True)
    audits = json.loads((folder/f"{product}_checks.json").read_text())
    overlaps = sum(bool(r["reports"]) and r[window] for r in audits)
    st.caption(f"Across both queues, {overlaps} of {annual['audited']} diverted observations had a WFIGS wildfire discovery within 1 km and one hour. Missing reports cannot establish a false alarm.")
    st.subheader("2026 validation")
    period = st.radio("2026 validation window",["winter","spring"],horizontal=True,
                      format_func=lambda v:"January and February" if v=="winter" else "March and April")
    spring = json.loads((ROOT/f"docs/{period}.json").read_text())
    sample = spring[product]
    study = sample[track]
    st.subheader("Independent test of the angle safeguard" if period=="winter" else "Original time holdout and safety review")
    st.write("For viewing zenith above 40 degrees, the safeguard keeps infrastructure review candidates in the alert queue. The spring audit informed this change. January and February were held back for a separate test.")
    st.caption(f"Previous policy {spring['policy']} | {spring['locations']:,} registry locations including {spring['added']:,} additions | {sample['granules']} granules | {sample['rows']:,} detections")
    st.caption(f"{spring['strict_added']:,} additions passed the strict location checks. Of those, {study['groups']['fresh_added']['sites']} had a qualifying detection in this sample.")
    a,b,c = st.columns(3)
    a.metric("New facilities observed",study["groups"]["added"]["sites"])
    b.metric("Strictly unseen sites",study["groups"]["fresh"]["sites"])
    c.metric("Wildfire incidents detected",f"{study['guarded']['events_detected']} / {study['guarded']['events']}")
    labels = {"all_sites":"All unique matches","added":"New registry entries","recurring":"Recurring heat",
              "added_recurring":"New entries with recurring heat","cold":"Archive and map exclusions",
              "fresh":"Also absent from development observations","fresh_added":"Strictly unseen and newly added",
              "fresh_recurring":"Strictly unseen with recurring heat","wide":"Wider exclusions (1 km)"}
    st.dataframe(pd.DataFrame([{"First visit":labels[k],"Sites":v["sites"],"Rows":v["rows"],
        "Initial flags":v["before"],"Before daytime checks":v["pre_daytime"],"Previous flags":v["after"],"Guarded flags":v["guarded"],
        "Sites flagged":v["guarded_sites"]} for k,v in study["groups"].items()]),hide_index=True)
    st.caption("Groups overlap. Strictly unseen sites exclude archived and development observations within 500 m, mapped emitters within 1 km and mapped solar arrays. New registry entries can have prior observations.")
    st.dataframe(pd.DataFrame([{"Across all observations":label,"Recurring flags":study[k]["recurring_alerts"],
        "Wildfire row recall":f"{study[k]['wildfire_recall']:.2%}","Incidents detected":study[k]["events_detected"],
        "First-day hits":study[k]["first_day_detected"]} for k,label in [("before","Initial"),("after","Previous policy"),("guarded","Angle safeguard")]]),hide_index=True)
    st.warning("Recurring heat and facility proximity are proxies. A routed detection can still be a real fire. Review all diversions.")
    st.caption(f"WFIGS discovery matches within 1 km and one hour, counting both queues once per observation: {sample['point_matches']} of {sample['audit_rows']} previous diversions and {sample['remaining_matches']} of {sample['guarded_rows']} guarded diversions. Missing reports cannot establish a false alarm.")
    st.download_button("Download validation results",json.dumps(spring,indent=2),period+".json")
    st.download_button("Download registry additions with March-April eligibility",(ROOT/"docs/spring_sites.csv").read_bytes(),"spring_sites.csv")
    st.download_button("Download first visits without history",(ROOT/f"docs/{period}_{product}.csv").read_bytes(),f"{period}_{product}.csv")
    st.subheader("May to October 2026 | Previous policy replay")
    report = json.loads((ROOT/("docs/compact-snpp.json" if sensor=="S-NPP" else "docs/compact-noaa20.json")).read_text())
    rows = []
    for key,title in [("no_history","500 m history check only"),("cold","500 m history + map exclusion"),("wide","1 km history + map exclusion")]:
        a = report["cohorts"][key]
        m = a[track]
        rows.append({"May–October 2026":title,"Sites":a["sites"],"Rows":a["rows"],
                     "Prior flags":m["before"],"Current flags":m["after"],
                     "Prior sites flagged":m["sites_before"],"Current sites flagged":m["sites_after"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.warning("Prior counts precede both daytime rules. Before the compact check, screening flagged 3 S-NPP and 7 NOAA-20 observations in the 500 m cohort with map exclusions. Only NOAA-20 changed in that study. These are small samples and proximity alone cannot establish false alarms.")
    st.caption("Both satellite samples informed development. NOAA-20 is a separate satellite replay with overlapping locations and dates. It is experimental and does not change the upload input format.")
    rows = []
    for k,a in report.items():
        if k=="cohorts":
            continue
        m = a[track]
        rows.append({"Window":("2026 full season" if k=="NOAA20" else k+" 2026" if k[0].isalpha() else k),
                     "Observations":a["rows"],"Incidents":m["after"]["events"],
                     "Prior hits":m["before"]["events_detected"],"Current hits":m["after"]["events_detected"],
                     "Added reviews":m["added"],"Wildfire rows diverted":m["wildfires"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.download_button("Download satellite comparison",json.dumps(report,indent=2),sensor+"_comparison.json")
    st.caption("All 12 daytime reviews across these windows had no WFIGS wildfire discovery within 1 km and one hour. A rejected version overlapped a reported wildfire at a high viewing angle.")
    st.subheader("Aerial evidence")
    aerial = ROOT/"docs/aerial"
    scenes = json.loads((aerial/"index.json").read_text())
    i = st.selectbox("Location or review example",range(len(scenes)),format_func=lambda j:scenes[j]["name"])
    scene = scenes[i]
    st.write(scene["note"])
    offset = "after" if scene["days"]>0 else "before"
    st.image(str(aerial/f"{i}.png"),caption=f"USDA NAIP | {scene['day']} | {abs(scene['days'])} days {offset} detection | 800 m across")
    st.caption(f"Center {scene['latitude']}, {scene['longitude']} | Detection {scene['utc']} | {scene['item']}")
    st.info("Imagery documents surrounding land use. The heat source remains unresolved in all five cases. The last two images show 2026 review locations using older imagery.")
    st.subheader("Five cases without a confirmed cause")
    evidence = json.loads((ROOT/"docs/dispatch.json").read_text())
    st.write("The expanded NFIRS search found no corroborating incident. The distances below are to a named road, not a confirmed incident location. Repeat detections are on other dates within 500 m.")
    rows = [{"UTC":r["utc"],"Latitude":r["latitude"],"Longitude":r["longitude"],"Dispatch lead":r["lead"],
             "Alarm offset (min)":r["alarm_minutes"],"Road distance (m)":r["road_m"],
             "Other dates":len({v["date"] for v in r["signals"]})} for r in evidence]
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.download_button("Download case evidence",json.dumps(evidence,indent=2),"dispatch.json")


with weather_tab:
    st.subheader("BB-POP weather context")
    st.write("Brightband predicts surface temperature, dew point and wind at the time and coordinates of each VIIRS granule. Weather is advisory. It does not remove any candidate from Viserion.")
    st.warning("One public forecast initialized August 7, 2026 at 00 UTC. Both sensors share the same weather and may see the same fires. This experiment cannot establish seasonal performance.")
    study = json.loads((ROOT/"docs/brightband.json").read_text())
    st.caption("Four members | Six-hour steps | One-day replay | No historical thermal features")
    st.write("The experimental rule would divert a candidate if at least three members predict both wind at or below 3 m/s and a temperature minus dew point of 5 °C or less. These thresholds are research assumptions.")
    table = []
    for code,name in [("VNP14IMG","S-NPP"),("VJ114IMG","NOAA-20")]:
        item = study["sensors"][code]
        for key,label in [("baseline","Viserion"),("experiment","Weather trial")]:
            a = item[key]
            table.append({"Satellite":name,"Decision":label,"Pixels":item["rows"],
                          "Candidates":a["candidates"],"Recurring flags":a["recurring_alerts"],
                          "Facility flags":a["site_flags"],"Wildfire pixels":a["wildfire_hits"],
                          "Incident hits":f"{a['events_detected']} / {a['events']}"})
    st.dataframe(pd.DataFrame(table),hide_index=True)
    st.caption("Recurring heat and unique facility matches are proxies. The wildfire comparison uses dated WFIGS perimeters. A single observation day cannot establish first-day detection for a full season.")
    st.info("17 of 19 trial diversions were recurring heat. Two NOAA-20 detections remain unresolved. Ten S-NPP diversions clustered in one area. None of the 19 matched a WFIGS wildfire discovery within 1 km and one hour.")
    with st.expander("Audit each satellite overpass"):
        detail = [row for item in study["sensors"].values() for row in item["granule_results"]]
        st.dataframe(pd.DataFrame(detail),hide_index=True)
    st.download_button("Download BB-POP comparison",json.dumps(study,indent=2),"brightband.json")
    st.subheader("Inspect local forecasts")
    st.write("Generate a private enriched parquet with python -m viserion.brightband. The model runs separately from the dashboard.")
    file = st.file_uploader("Weather-enriched VIIRS parquet",type=["parquet"],key="bb_weather")
    if file is not None:
        try:
            data = pd.read_parquet(file)
            cols = ["granule_id","latitude","longitude","bbpop_init_utc","bbpop_lead_h",
                    "bbpop_members","bbpop_temp_c","bbpop_dewpoint_c","bbpop_wind_ms",
                    "bbpop_wind_sd_ms","bbpop_moist_calm","bbpop_dry_windy"]
            st.dataframe(data[cols],hide_index=True)
            st.caption("Fractions are shares of ensemble members, not calibrated fire probabilities. Dry and windy means a temperature minus dew point of at least 10 °C and wind of at least 5 m/s.")
        except (KeyError,ValueError,TypeError) as exc:
            st.error(f"Expected a BB-POP enriched table. {exc}")
    st.caption("Complex terrain includes ridges, valleys and steep slopes that change local airflow. The 1.5° input grid can miss these local effects. Model checkpoints are licensed CC BY-NC-SA 4.0.")
    st.markdown("[Brightband model and licenses](https://github.com/brightbandtech/bb-pop)")
