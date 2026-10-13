"""Green Building Digital Twin (n's part).

Run with:  python -m streamlit run app.py
Input : CV JSON files from s (upload them, or drop them in the input/ folder)
Output: twin JSON files in output/ for a (GenAI)
"""
import json
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
import engine
import storage

st.set_page_config(page_title="Green Building Digital Twin", layout="wide")
storage.ensure_dirs()

st.title("Green Building Digital Twin")
st.caption(
    "Counts and on/off states come from the CV detections. Energy, cost and CO2 are "
    "estimates from rated watts unless the input file carries a measured value."
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Input")
    source = st.radio("Where are s's CV files?", ["Upload files", "Read input/ folder"])
    uploads = []
    if source == "Upload files":
        uploads = st.file_uploader("CV JSON files", type=["json"], accept_multiple_files=True)
    else:
        st.caption(f"Reading every .json file in:\n{config.INPUT_DIR}")

    st.header("Settings")
    tariff = st.number_input(
        "Electricity tariff (Rs per kWh)", min_value=0.0,
        value=float(config.DEFAULT_TARIFF_INR_PER_KWH), step=0.5,
    )
    duration_h = st.number_input(
        "Hours the detected state is assumed to last", min_value=0.1, value=1.0, step=0.5,
    )
    min_conf = st.slider(
        "Minimum detection confidence", 0.0, 1.0, float(config.DEFAULT_MIN_CONFIDENCE), 0.05,
    )
    assume_on = st.checkbox(
        "Assume appliances with unknown state are ON", value=True,
        help="CV cannot tell if a fan/AC is running from one image. Counts them as on so energy is not 0.",
    )
    autosave = st.checkbox("Save outputs for a automatically", value=True)
    auto_refresh = st.checkbox("Auto-refresh (folder mode)", value=False)
    interval = st.number_input("Refresh every (seconds)", min_value=2, value=5, step=1)

# ------------------------------------------------------------------ load input
raw_items = []      # (source name, reading dict)
load_errors = []
if source == "Upload files":
    for f in uploads or []:
        readings, err = storage.parse_json_bytes(f.getvalue(), f.name)
        if err:
            load_errors.append(err)
        raw_items.extend((f.name, r) for r in readings)
else:
    for name, readings, err in storage.read_input_folder():
        if err:
            load_errors.append(err)
        raw_items.extend((name, r) for r in readings)

# ------------------------------------------------------------------ process
settings_all = storage.load_settings()
by_key = {}
rejected = []
for src, rd in raw_items:
    errors, warnings, clean = engine.validate_reading(rd)
    if errors:
        rejected.append({"file": src, "problems": "; ".join(errors)})
        continue
    res = engine.compute_twin(
        clean, settings_all.get(clean["room_id"], {}), tariff, duration_h, min_conf,
        assume_unknown_on=assume_on,
    )
    res["warnings"] = warnings
    res["source"] = src
    by_key[(clean["room_id"], clean["timestamp"])] = res
results = list(by_key.values())

latest = {}
for r in results:
    rid = r["output"]["room_id"]
    if rid not in latest or engine.ts_key(r["output"]["timestamp"]) >= engine.ts_key(
        latest[rid]["output"]["timestamp"]
    ):
        latest[rid] = r

if load_errors:
    for e in load_errors:
        st.error(e)
if rejected:
    with st.expander(f"{len(rejected)} reading(s) rejected (fix these in the CV output)"):
        st.dataframe(pd.DataFrame(rejected))

saved_note = None
if results and autosave:
    try:
        storage.save_outputs([r["output"] for r in latest.values()])
        storage.upsert_history([engine.history_row(r) for r in results])
        saved_note = f"Saved for a: {config.OUTPUT_DIR}"
    except OSError as e:
        st.error(f"Could not save outputs: {e}")


# ------------------------------------------------------------------ helpers
SYMBOLS = {
    "person": "circle", "light": "star", "fan": "hexagram", "ac": "square",
    "projector": "diamond", "screen": "triangle-up", "computer": "pentagon",
}


def build_plan(objects):
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, y0=0, x1=1, y1=1, line=dict(color="#888780", width=1.5))
    groups = {}
    for o in objects:
        state = None if o["category"] == "person" else o["state"]
        groups.setdefault((o["category"], state), []).append(o)
    for (cat, state), items in groups.items():
        if cat == "person":
            color, fill, name = "#1D9E75", "#1D9E75", "person"
        elif state == "on":
            color, fill, name = "#BA7517", "#EF9F27", f"{cat} (on)"
        elif state == "off":
            color, fill, name = "#5F5E5A", "#B4B2A9", f"{cat} (off)"
        else:
            color, fill, name = "#5F5E5A", "rgba(0,0,0,0)", f"{cat} (unknown)"
        fig.add_trace(go.Scatter(
            x=[i["x"] for i in items], y=[i["y"] for i in items], mode="markers", name=name,
            marker=dict(symbol=SYMBOLS.get(cat, "x"), size=14, color=fill, line=dict(color=color, width=2)),
            text=[f"{i['type']} | {i['state']} | confidence {i['confidence']:.2f}" for i in items],
            hoverinfo="text",
        ))
    fig.update_layout(
        height=480, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[-0.05, 1.05], showgrid=False, zeroline=False, title="left to right"),
        yaxis=dict(range=[1.05, -0.05], showgrid=False, zeroline=False, title="top to bottom"),
    )
    return fig


def util_status(u):
    if u is None:
        return "no seat data"
    if u < config.LOW_UTILISATION_PCT:
        return "low"
    if u < 50:
        return "medium"
    return "good"


# ------------------------------------------------------------------ main page
if not results:
    st.info(
        "No valid CV readings loaded yet. Upload s's JSON files in the sidebar, or switch to "
        "'Read input/ folder' and put the files in the input/ folder. "
        "See README.md for the exact format."
    )
else:
    if saved_note:
        st.caption(saved_note)

    tab_over, tab_room, tab_hist, tab_whatif, tab_out = st.tabs(
        ["Overview", "Room twin", "History", "What-if", "Output for GenAI"]
    )

    # ---------------- overview
    with tab_over:
        rows = []
        for rid, r in sorted(latest.items()):
            o, d = r["output"], r["details"]
            rows.append({
                "room": rid, "timestamp": o["timestamp"], "people": d["people_count"],
                "utilisation_pct": o["utilisation_pct"], "energy_kwh_est": o["energy_kwh_est"],
                "cost_inr_est": o["cost_inr_est"], "co2_kg_est": o["co2_kg_est"],
                "alerts": len(o["alerts"]), "data_source": o["data_source"],
            })
        df = pd.DataFrame(rows)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rooms", len(df))
        c2.metric("Energy (kWh)", f"{df['energy_kwh_est'].sum():.3f}")
        c3.metric("Cost (Rs)", f"{df['cost_inr_est'].sum():.2f}")
        c4.metric("Alerts", int(df["alerts"].sum()))
        st.dataframe(df)

        dfu = df.dropna(subset=["utilisation_pct"]).copy()
        if not dfu.empty:
            dfu["status"] = dfu["utilisation_pct"].map(util_status)
            fig = px.bar(
                dfu, x="room", y="utilisation_pct", color="status",
                color_discrete_map={"low": "#E24B4A", "medium": "#EF9F27", "good": "#1D9E75"},
                range_y=[0, max(100, float(dfu["utilisation_pct"].max()))],
                labels={"utilisation_pct": "Seats in use (%)"},
            )
            st.plotly_chart(fig, key="util_chart")
            st.caption("Low is under 20% of seats in use, medium 20-50%, good 50% and above.")

    # ---------------- room twin
    with tab_room:
        room_id = st.selectbox("Room", sorted(latest))
        r = latest[room_id]
        o, d = r["output"], r["details"]

        cur = settings_all.get(room_id, {})
        cur_type = cur.get("room_type", "unspecified")
        with st.form(f"settings_{room_id}"):
            s1, s2 = st.columns(2)
            rt = s1.selectbox(
                "Room type", config.ROOM_TYPES,
                index=config.ROOM_TYPES.index(cur_type) if cur_type in config.ROOM_TYPES else 0,
            )
            area = s2.number_input(
                "Room area in m2 (0 = not provided)", min_value=0.0,
                value=float(cur.get("area_m2", 0.0) or 0.0), step=1.0,
            )
            if st.form_submit_button("Save room settings"):
                storage.save_room_settings(room_id, rt, area)
                st.rerun()

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("People", d["people_count"])
        m2.metric("Seats in use", f"{d['seats_occupied']} / {d['seats_total']}")
        m3.metric("Utilisation", "n/a" if o["utilisation_pct"] is None else f"{o['utilisation_pct']}%")
        m4.metric("Energy (kWh)", o["energy_kwh_est"])
        m5.metric("Cost (Rs)", o["cost_inr_est"])
        m6.metric("CO2 (kg)", o["co2_kg_est"])
        st.caption(
            f"Energy, cost and CO2 are {o['data_source']}. Reading time: {o['timestamp']}. "
            f"Assumed duration: {d['duration_h']:g} h at Rs {d['tariff']:g} per kWh."
        )
        if d["m2_per_person"] is not None:
            st.caption(f"Floor area per person: {d['m2_per_person']:.2f} m2")
        if d["kwh_per_m2"] is not None:
            st.caption(f"Energy per m2: {d['kwh_per_m2']:.4f} kWh")

        if o["alerts"]:
            for a in o["alerts"]:
                st.warning(a)
        else:
            st.success("No alerts for this reading.")
        for c in d["checks"] + r["warnings"]:
            st.info(c)

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Room plan from CV detections")
            if d["objects_used"]:
                st.plotly_chart(build_plan(d["objects_used"]), key=f"plan_{room_id}")
                st.caption("Positions are as reported by the CV (0 to 1 across the image).")
            else:
                st.write("No detections above the confidence threshold.")
        with right:
            st.subheader("Appliances on")
            if d["appliances_on"]:
                st.dataframe(pd.DataFrame(d["appliances_on"]))
                st.caption(f"Total rated power: {d['power_w']} W")
            else:
                st.write("None detected as on.")
            if d["unknown_state"]:
                st.subheader("Unknown state")
                st.dataframe(pd.DataFrame(d["unknown_state"]))

    # ---------------- history
    with tab_hist:
        hist = storage.load_history()
        if not hist:
            st.write("No history saved yet. Turn on automatic saving in the sidebar.")
        else:
            hdf = pd.DataFrame(hist)
            hdf["time"] = pd.to_datetime(hdf["timestamp"], errors="coerce", utc=True)
            hdf = hdf.sort_values("time")
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Readings stored", len(hdf))
            h2.metric("Wasted so far (kWh)", f"{hdf['waste_kwh_est'].sum():.3f}")
            h3.metric("Wasted so far (Rs)", f"{hdf['waste_cost_inr_est'].sum():.2f}")
            h4.metric("Total CO2 (kg)", f"{hdf['co2_kg_est'].sum():.3f}")
            st.caption(
                "Waste counts appliance energy in readings where nobody was in the room. "
                "Each reading covers the assumed duration set in the sidebar when it was saved."
            )
            fig = px.line(
                hdf, x="time", y="energy_kwh_est", color="room_id", markers=True,
                labels={"energy_kwh_est": "Energy per reading (kWh)", "time": "Time"},
            )
            st.plotly_chart(fig, key="hist_chart")
            st.dataframe(hdf.drop(columns=["time"]))
            with st.expander("Clear history"):
                sure = st.checkbox("I understand this deletes all stored readings")
                if st.button("Clear history") and sure:
                    storage.clear_history()
                    st.rerun()

    # ---------------- what-if
    with tab_whatif:
        st.write(
            "If these appliances were switched off in rooms where nobody was detected, "
            "how much would be saved? This uses the latest reading of each room."
        )
        cats = st.multiselect(
            "Switch off in empty rooms", list(config.APPLIANCE_WATTS),
            default=["light", "fan", "ac"],
        )
        rows = []
        for rid, r in sorted(latest.items()):
            d = r["details"]
            if d["people_count"] != 0:
                continue
            watts = sum(a["watts"] for a in d["appliances_on"] if a["category"] in cats)
            kwh = watts / 1000.0 * d["duration_h"]
            if kwh > 0:
                rows.append({
                    "room": rid, "saved_kwh": round(kwh, 3),
                    "saved_inr": round(kwh * d["tariff"], 2),
                    "saved_co2_kg": round(kwh * config.CO2_KG_PER_KWH, 3),
                })
        before = sum(r["output"]["energy_kwh_est"] for r in latest.values())
        if rows:
            sdf = pd.DataFrame(rows)
            saved = float(sdf["saved_kwh"].sum())
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Saved (kWh)", f"{saved:.3f}")
            w2.metric("Saved (Rs)", f"{sdf['saved_inr'].sum():.2f}")
            w3.metric("Saved CO2 (kg)", f"{sdf['saved_co2_kg'].sum():.3f}")
            w4.metric("Share of total", f"{(saved / before * 100) if before > 0 else 0:.1f}%")
            st.dataframe(sdf)
            cmp_df = pd.DataFrame({
                "scenario": ["Now", "After switching off"],
                "energy_kwh": [before, max(before - saved, 0.0)],
            })
            st.plotly_chart(
                px.bar(cmp_df, x="scenario", y="energy_kwh", labels={"energy_kwh": "Energy (kWh)"}),
                key="whatif_chart",
            )
        else:
            st.success("Nothing to save: no selected appliances are on in empty rooms.")

    # ---------------- output for GenAI
    with tab_out:
        st.write(f"These files are written to {config.OUTPUT_DIR} for a:")
        st.write(
            "twin_<room_id>.json (latest reading of each room), twin_all.json (all rooms), "
            "history.json (every stored reading)."
        )
        all_out = [r["output"] for r in latest.values()]
        sel = st.selectbox("Preview room", sorted(latest), key="out_room")
        st.json(latest[sel]["output"])
        st.download_button(
            "Download this room (JSON)", json.dumps(latest[sel]["output"], indent=2),
            file_name=f"twin_{storage.safe_name(sel)}.json", mime="application/json",
        )
        st.download_button(
            "Download all rooms (JSON)", json.dumps(all_out, indent=2),
            file_name="twin_all.json", mime="application/json",
        )

# ------------------------------------------------------------------ auto refresh
if source == "Read input/ folder" and auto_refresh:
    time.sleep(int(interval))
    st.rerun()
