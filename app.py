import os
import sqlite3
import json
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
import folium
import plotly.express as px
from folium.plugins import HeatMap
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ============================================================
# RESCUEROUTE AI - SINGLE-FILE ACADEMIC DECISION-SUPPORT DEMO
# ============================================================

APP_TITLE = "RescueRoute AI"
DB_PATH = os.getenv("RESCUEROUTE_DB", "rescueroute.db")
LAHORE = (31.5204, 74.3587)
LAT_BOUNDS = (31.20, 31.75)
LON_BOUNDS = (74.05, 74.65)

st.set_page_config(
    page_title="RescueRoute AI | Lahore",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp {background:#f8fafc;color:#0f172a}
[data-testid="stSidebar"] {background:#ffffff;border-right:1px solid #cbd5e1}
.block-container {padding-top:3.8rem;padding-bottom:2rem}
.hero {padding:24px 28px;border:1px solid #1e293b;border-radius:16px;
       background:linear-gradient(120deg,#0f172a,#1e293b);
       margin-bottom:1rem;box-shadow:0 4px 6px -1px rgba(0,0,0,0.1)}
.hero h1 {margin:0;color:#ffffff !important;font-size:2rem;letter-spacing:.04em}
.hero p {margin:.4rem 0 0;color:#cbd5e1 !important}
div[data-testid="stMetric"] {background:#ffffff;border:1px solid #cbd5e1;
  padding:14px;border-radius:12px;box-shadow:0 1px 2px rgba(0,0,0,0.05)}
div[data-testid="stMetricLabel"] {color:#475569 !important}
div[data-testid="stMetricValue"] {color:#0f172a !important}
div.stButton>button {border-radius:9px;font-weight:600}
.small-note {font-size:.82rem;color:#64748b}
</style>
""", unsafe_allow_html=True)




# ------------------------- DATABASE ---------------------------

def connect_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect_db() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_type TEXT NOT NULL,
            description TEXT,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            severity TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Reported',
            created_at TEXT NOT NULL
        )
        """)
        count = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        if count == 0:
            now = datetime.now()
            demo = [
                ("Waterlogging", "Demonstration report: standing water after rain", 31.5208, 74.3580, "High", "Verified", now-timedelta(hours=2)),
                ("Road blockage", "Demonstration report: partial lane blockage", 31.4697, 74.2728, "Medium", "Reported", now-timedelta(hours=5)),
                ("Accident", "Demonstration report: minor collision", 31.5497, 74.3436, "High", "Verified", now-timedelta(days=1)),
                ("Fire", "Demonstration report: smoke reported", 31.4830, 74.3250, "Critical", "Reported", now-timedelta(days=2)),
                ("Waterlogging", "Demonstration report: low-lying road affected", 31.4330, 74.3000, "Medium", "Resolved", now-timedelta(days=3)),
            ]
            conn.executemany("""
                INSERT INTO incidents
                (incident_type, description, latitude, longitude, severity, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, [(a,b,c,d,e,f,g.isoformat(timespec="seconds")) for a,b,c,d,e,f,g in demo])


def load_incidents(include_resolved=True):
    with connect_db() as conn:
        if include_resolved:
            rows = conn.execute("SELECT * FROM incidents ORDER BY created_at DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM incidents WHERE status != 'Resolved' ORDER BY created_at DESC"
            ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def add_incident(kind, description, lat, lon, severity):
    with connect_db() as conn:
        conn.execute("""
            INSERT INTO incidents
            (incident_type, description, latitude, longitude, severity, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'Reported', ?)
        """, (kind, description, lat, lon, severity, datetime.now().isoformat(timespec="seconds")))


def update_status(incident_id, status):
    with connect_db() as conn:
        conn.execute("UPDATE incidents SET status=? WHERE id=?", (status, int(incident_id)))


# ---------------------- WEATHER SERVICE -----------------------

@st.cache_data(ttl=900, show_spinner=False)
def get_weather():
    """Open-Meteo current conditions for Lahore; gracefully works offline."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAHORE[0], "longitude": LAHORE[1],
        "current": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m",
        "timezone": "Asia/Karachi",
    }
    try:
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        data = r.json()["current"]
        return {
            "temperature": float(data.get("temperature_2m", 0)),
            "humidity": float(data.get("relative_humidity_2m", 0)),
            "rain": float(data.get("rain", 0)),
            "precipitation": float(data.get("precipitation", 0)),
            "wind": float(data.get("wind_speed_10m", 0)),
            "source": "Open-Meteo live API",
        }
    except Exception:
        return {
            "temperature": 0.0, "humidity": 0.0, "rain": 0.0,
            "precipitation": 0.0, "wind": 0.0,
            "source": "Unavailable - weather values not used",
        }


# --------------------- MACHINE LEARNING -----------------------

@st.cache_resource
def train_risk_model():
    """
    Train an educational Random Forest on generated labelled examples.
    This is a demonstration model, NOT a validated emergency forecast.
    """
    rng = np.random.default_rng(42)
    n = 5000
    rainfall = rng.gamma(1.4, 2.0, n).clip(0, 25)
    nearby_reports = rng.poisson(1.2, n).clip(0, 8)
    historical_rate = rng.gamma(1.2, 1.5, n).clip(0, 12)
    hour = rng.integers(0, 24, n)
    road_type = rng.integers(0, 4, n)
    # Transparent synthetic rule used to generate training labels.
    score = (rainfall * 1.8 + nearby_reports * 5.0 +
             historical_rate * 2.1 + ((hour >= 7) & (hour <= 10))*5 +
             ((hour >= 16) & (hour <= 20))*4 + road_type*1.3)
    labels = np.where(score >= 48, 2, np.where(score >= 24, 1, 0))
    X = pd.DataFrame({
        "rainfall_mm": rainfall,
        "nearby_reports": nearby_reports,
        "historical_incident_rate": historical_rate,
        "hour": hour,
        "road_type_code": road_type,
    })
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = RandomForestClassifier(
        n_estimators=160, max_depth=10, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, accuracy_score(y_test, pred), X.columns.tolist()


def predict_risk(model, rainfall, reports, historical_rate, hour, road_type):
    row = pd.DataFrame([{
        "rainfall_mm": rainfall,
        "nearby_reports": reports,
        "historical_incident_rate": historical_rate,
        "hour": hour,
        "road_type_code": road_type,
    }])
    probs = model.predict_proba(row)[0]
    idx = int(np.argmax(probs))
    names = ["Low", "Medium", "High"]
    return names[idx], float(probs[idx]), probs


# ------------------------- MAPS -------------------------------

def make_map(df, center=LAHORE, zoom=11, route_coords=None):
    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap")
    folium.Marker(
        LAHORE, tooltip="Lahore city centre",
        popup="Lahore, Pakistan",
        icon=folium.Icon(color="blue", icon="info-sign")
    ).add_to(m)

    if not df.empty:
        colors = {"Low": "green", "Medium": "orange", "High": "red", "Critical": "darkred"}
        for _, row in df.iterrows():
            if row["status"] == "Resolved":
                continue
            color = colors.get(row["severity"], "gray")
            folium.CircleMarker(
                [row["latitude"], row["longitude"]],
                radius=8, color=color, fill=True, fill_opacity=0.85,
                tooltip=f"#{row['id']} {row['incident_type']} | {row['severity']}",
                popup=folium.Popup(
                    f"<b>{row['incident_type']}</b><br>{row['description']}<br>"
                    f"Severity: {row['severity']}<br>Status: {row['status']}", max_width=260
                )
            ).add_to(m)

    if route_coords:
        folium.PolyLine(route_coords, color="#22c55e", weight=6, opacity=0.9,
                        tooltip="Suggested route (OSRM road route)").add_to(m)
    return m


# --------------------- ROUTING SERVICE ------------------------

def get_route(start, end):
    """
    Request a road route from the public OSRM demo service.
    Coordinates are (latitude, longitude). OSRM expects lon,lat.
    """
    url = (
        f"https://router.project-osrm.org/route/v1/driving/"
        f"{start[1]},{start[0]};{end[1]},{end[0]}"
    )
    params = {"overview": "full", "geometries": "geojson", "alternatives": "true"}
    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise ValueError("No route was returned for these locations.")
    routes = payload["routes"]
    results = []
    for route in routes:
        coords = route["geometry"]["coordinates"]
        latlon = [(lat, lon) for lon, lat in coords]
        results.append({
            "distance_km": route["distance"] / 1000,
            "duration_min": route["duration"] / 60,
            "coords": latlon,
        })
    return results


def route_hazard_score(coords, incidents):
    """Simple proximity score: counts active incidents within ~350 m of route points."""
    if incidents.empty or not coords:
        return 0, []
    active = incidents[incidents["status"] != "Resolved"]
    if active.empty:
        return 0, []
    near = []
    # Sample route points to keep calculation lightweight.
    sampled = coords[::max(1, len(coords)//100)]
    for _, incident in active.iterrows():
        min_dist = min(
            haversine(incident["latitude"], incident["longitude"], lat, lon)
            for lat, lon in sampled
        )
        if min_dist <= 0.35:
            near.append(int(incident["id"]))
    return len(near), near


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dlat/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlon/2)**2
    return 2*r*math.asin(math.sqrt(a))


# --------------------------- APP ------------------------------

init_db()
model, model_accuracy, feature_names = train_risk_model()
incidents = load_incidents()
active = incidents[incidents["status"] != "Resolved"] if not incidents.empty else incidents

with st.sidebar:
    st.markdown("## 🚨 RESCUEROUTE AI")
    st.caption("LAHORE EMERGENCY INTELLIGENCE")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Live Incident Map", "Report Incident",
         "Route Intelligence", "AI Risk Prediction", "Incident Control", "Analytics", "About"]
    )
    st.divider()
    st.success("Application running")
    st.caption("Coverage: Lahore, Pakistan")
    st.caption("Mode: Academic decision-support prototype")

st.markdown("""
<div class="hero">
  <h1>RESCUEROUTE AI</h1>
  <p>Intelligent Emergency Response &amp; Risk-Aware Route Decision Support · Lahore, Pakistan</p>
</div>
""", unsafe_allow_html=True)

st.caption(f"COMMAND CENTRE  ·  {datetime.now().strftime('%d %B %Y, %I:%M:%S %p')}")

if page == "Overview":
    weather = get_weather()
    st.subheader("Emergency Operations Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active incidents", len(active))
    c2.metric("High / critical", int(active["severity"].isin(["High", "Critical"]).sum()) if not active.empty else 0)
    c3.metric("Total reports", len(incidents))
    c4.metric("ML test accuracy*", f"{model_accuracy:.1%}")
    st.caption("*Accuracy is measured against synthetic teaching labels, not real emergency outcomes.")

    left, right = st.columns([1.8, 1])
    with left:
        st.markdown("### Lahore incident map")
        st_folium(make_map(incidents), height=470, use_container_width=True, returned_objects=[])
        st.caption("Incident pins are stored in the local SQLite database. Initial records are labelled demonstration reports.")
    with right:
        st.markdown("### Current weather")
        st.metric("Temperature", f"{weather['temperature']:.1f} °C" if weather["source"].startswith("Open") else "Unavailable")
        st.metric("Rainfall", f"{weather['rain']:.1f} mm" if weather["source"].startswith("Open") else "Unavailable")
        st.metric("Humidity", f"{weather['humidity']:.0f}%" if weather["source"].startswith("Open") else "Unavailable")
        st.caption(weather["source"])
        st.info("Weather is contextual information. The model's demo training data is synthetic.")

    st.markdown("### Latest incident reports")
    if incidents.empty:
        st.info("No reports yet.")
    else:
        st.dataframe(
            incidents[["id", "incident_type", "severity", "status", "created_at"]].head(8),
            use_container_width=True, hide_index=True
        )

elif page == "Live Incident Map":
    st.subheader("Lahore | Live Incident Map")
    st.caption("Map updates from saved incident records when the page is rerun.")
    st_folium(make_map(incidents), height=620, use_container_width=True, returned_objects=[])
    st.caption("Green = low, orange = medium, red = high, dark red = critical. Resolved reports are hidden.")

elif page == "Report Incident":
    st.subheader("Citizen Incident Reporting")
    st.write("Submit a road hazard or emergency observation for administrator review.")
    with st.form("incident_form", clear_on_submit=True):
        a, b = st.columns(2)
        with a:
            kind = st.selectbox("Incident type", ["Road blockage", "Waterlogging", "Accident", "Fire", "Other"])
            severity = st.selectbox("Initial severity", ["Low", "Medium", "High", "Critical"], index=1)
            lat = st.number_input("Latitude", min_value=LAT_BOUNDS[0], max_value=LAT_BOUNDS[1], value=31.5204, format="%.6f")
        with b:
            description = st.text_area("Description", placeholder="Describe what you observed...")
            lon = st.number_input("Longitude", min_value=LON_BOUNDS[0], max_value=LON_BOUNDS[1], value=74.3587, format="%.6f")
        submitted = st.form_submit_button("Submit incident report", type="primary", use_container_width=True)
        if submitted:
            if not description.strip():
                st.error("Please add a short description.")
            else:
                add_incident(kind, description.strip(), lat, lon, severity)
                st.success("Incident saved successfully. It is marked Reported and awaits verification.")
                st.rerun()
    st.info("For a demonstration, use coordinates within Lahore. Reports are stored in SQLite in this deployment instance.")

elif page == "Route Intelligence":
    st.subheader("Risk-aware route comparison")
    st.caption("Road routes are supplied by the public OSRM demo routing service. Nearby reported incidents are used as a simple hazard indicator.")
    destinations = {
        "Lahore General Hospital": (31.4816, 74.3290),
        "Mayo Hospital": (31.5701, 74.3075),
        "Jinnah Hospital": (31.4880, 74.2980),
        "Services Hospital": (31.5350, 74.3330),
        "Shaukat Khanum Hospital": (31.4514, 74.2728),
    }
    c1, c2 = st.columns(2)
    with c1:
        start_lat = st.number_input("Start latitude", value=31.5204, format="%.6f")
        start_lon = st.number_input("Start longitude", value=74.3587, format="%.6f")
    with c2:
        destination_name = st.selectbox("Destination", list(destinations.keys()))
        end_lat, end_lon = destinations[destination_name]
        st.write(f"Destination coordinates: {end_lat:.4f}, {end_lon:.4f}")
    if st.button("Calculate routes", type="primary"):
        try:
            with st.spinner("Requesting road routes..."):
                routes = get_route((start_lat, start_lon), (end_lat, end_lon))
            route_rows = []
            for i, route in enumerate(routes, start=1):
                count, ids = route_hazard_score(route["coords"], incidents)
                # This is a transparent heuristic, not a calibrated safety probability.
                route["nearby_incidents"] = count
                route["incident_ids"] = ids
                route["route_number"] = i
                route["risk_label"] = "Higher reported exposure" if count >= 2 else ("Some reported exposure" if count == 1 else "No nearby reports found")
                route_rows.append(route)
            best = min(route_rows, key=lambda x: (x["nearby_incidents"], x["duration_min"]))
            st.success(f"Suggested option: Route {best['route_number']} — lowest nearby reported-incident count, then travel time.")
            st.dataframe(pd.DataFrame([{
                "Route": f"Route {r['route_number']}",
                "Distance (km)": round(r["distance_km"], 2),
                "Estimated time (min)": round(r["duration_min"], 1),
                "Nearby active reports": r["nearby_incidents"],
                "Exposure indicator": r["risk_label"],
            } for r in route_rows]), use_container_width=True, hide_index=True)
            route_map = make_map(incidents, center=(start_lat, start_lon), zoom=12, route_coords=best["coords"])
            folium.Marker((start_lat, start_lon), tooltip="Start", icon=folium.Icon(color="green")).add_to(route_map)
            folium.Marker((end_lat, end_lon), tooltip=destination_name, icon=folium.Icon(color="blue")).add_to(route_map)
            st_folium(route_map, height=520, use_container_width=True, returned_objects=[])
            st.warning("This is an academic route decision-support demo, not an emergency navigation service. OSRM travel times are estimates; incident reports may be incomplete or unverified.")
        except Exception as e:
            st.error(f"Route service could not complete the request: {e}")
            st.info("Check your internet connection and try again.")

elif page == "AI Risk Prediction":
    st.subheader("AI hazard-risk assessment")
    st.warning("Educational model: trained on synthetic labelled examples. It is not validated for real-world emergency forecasting.")
    c1, c2 = st.columns(2)
    with c1:
        rainfall = st.slider("Rainfall (mm)", 0.0, 25.0, 2.0, 0.5)
        reports = st.slider("Nearby incident reports", 0, 8, 1)
        historical = st.slider("Historical incident rate (relative index)", 0.0, 12.0, 2.0, 0.5)
    with c2:
        hour = st.slider("Hour of day", 0, 23, datetime.now().hour)
        road_type = st.selectbox("Road category", ["Local", "Collector", "Arterial", "Major"], index=1)
        road_code = ["Local", "Collector", "Arterial", "Major"].index(road_type)
    if st.button("Predict risk level", type="primary"):
        label, confidence, probs = predict_risk(model, rainfall, reports, historical, hour, road_code)
        st.markdown(f"### Predicted category: **{label}**")
        st.metric("Model confidence for selected class", f"{confidence:.1%}")
        st.plotly_chart(px.bar(
            x=["Low", "Medium", "High"], y=probs,
            labels={"x": "Risk category", "y": "Model probability"},
            title="Model class probabilities"
        ), use_container_width=True)
        st.caption("Confidence is the model's class probability, not a guarantee of actual danger.")

elif page == "Incident Control":
    st.subheader("Administrator incident control")
    if incidents.empty:
        st.info("No incidents available.")
    else:
        st.dataframe(incidents, use_container_width=True, hide_index=True)
        selected = st.selectbox("Select incident ID", incidents["id"].tolist())
        new_status = st.selectbox("Update status", ["Reported", "Verified", "Resolved"])
        if st.button("Update incident status", type="primary"):
            update_status(selected, new_status)
            st.success(f"Incident #{selected} updated to {new_status}.")
            st.rerun()

elif page == "Analytics":
    st.subheader("Incident analytics")
    if incidents.empty:
        st.info("No data to analyse.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            counts = incidents.groupby("incident_type").size().reset_index(name="Reports")
            st.plotly_chart(px.bar(counts, x="incident_type", y="Reports", title="Reports by incident type"), use_container_width=True)
        with c2:
            sev = incidents.groupby("severity").size().reset_index(name="Reports")
            st.plotly_chart(px.pie(sev, names="severity", values="Reports", title="Severity distribution"), use_container_width=True)
        daily = incidents.copy()
        daily["date"] = pd.to_datetime(daily["created_at"]).dt.date
        trend = daily.groupby("date").size().reset_index(name="Reports")
        st.plotly_chart(px.line(trend, x="date", y="Reports", markers=True, title="Incident reporting trend"), use_container_width=True)

elif page == "About":
    st.subheader("About RescueRoute AI")
    st.write("""
    RescueRoute AI is an academic decision-support prototype for Lahore. It combines
    incident reporting, geographic visualization, a teaching machine-learning model,
    weather context and road-route comparison in one application.
    """)
    st.markdown("""
    **Core components**
    - Streamlit: interactive Python web interface.
    - SQLite: lightweight persistent local database.
    - Scikit-learn: Random Forest risk-category model.
    - Folium / OpenStreetMap: geographic visualization.
    - OSRM: road-route geometry and estimated travel time.
    - Open-Meteo: current weather context.
    - Plotly: interactive analytics.

    **Limitations**
    - Initial sample incidents are demonstrations, not confirmed live events.
    - Synthetic training labels do not establish real-world predictive accuracy.
    - Route hazard scoring only checks proximity to reports in this database.
    - No emergency dispatch, ambulance integration or guaranteed safe-route service.
    """)

st.divider()
st.caption("RESCUEROUTE AI · Academic prototype · Lahore, Pakistan · Verify all emergency information independently.")
