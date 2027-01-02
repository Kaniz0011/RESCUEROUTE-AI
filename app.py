import os
import html
import math
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
import folium
import plotly.express as px
import plotly.graph_objects as go
from folium.plugins import HeatMap
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ============================================================
# RESCUEROUTE AI - SINGLE-FILE ACADEMIC DECISION-SUPPORT DEMO
# ============================================================

DB_PATH = os.getenv("RESCUEROUTE_DB", "rescueroute.db")

CITIES = {
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Islamabad": (33.6844, 73.0479),
    "Rawalpindi": (33.5651, 73.0169),
    "Faisalabad": (31.4504, 73.1350),
    "Multan": (30.1575, 71.5249),
    "Peshawar": (34.0151, 71.5249),
    "Quetta": (30.1798, 66.9750),
    "Hyderabad": (25.3960, 68.3578),
    "Gujranwala": (32.1877, 74.1945),
    "Sialkot": (32.4945, 74.5229),
    "Sargodha": (32.0836, 72.6711),
    "Bahawalpur": (29.3956, 71.6833),
    "Sukkur": (27.7052, 68.8574),
    "Abbottabad": (34.1463, 73.2117),
    "Gwadar": (25.1264, 62.3225),
    "Muzaffarabad": (34.3700, 73.4711),
    "Gilgit": (35.9208, 74.3144),
    "Skardu": (35.2971, 75.6333),
}

# Incident type -> (circle colour, colour name shown in the legend)
TYPE_STYLES = {
    "Waterlogging": ("#e53935", "Red"),
    "Fire": ("#722f37", "Wine red"),
    "Road blockage": ("#f59e0b", "Orange"),
    "Accident": ("#7c3aed", "Purple"),
    "Other": ("#64748b", "Grey"),
}
SEVERITY_RADIUS = {"Low": 6, "Medium": 8, "High": 11, "Critical": 14}

LAHORE_HOSPITALS = {
    "Lahore General Hospital": (31.4816, 74.3290),
    "Mayo Hospital": (31.5701, 74.3075),
    "Jinnah Hospital": (31.4880, 74.2980),
    "Services Hospital": (31.5350, 74.3330),
    "Shaukat Khanum Hospital": (31.4514, 74.2728),
}

st.set_page_config(page_title="RescueRoute AI | Pakistan", page_icon="🚨",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp {background:#f8fafc;color:#0f172a}
[data-testid="stSidebar"] {background:#ffffff;border-right:1px solid #cbd5e1}
.block-container {padding-top:3.8rem;padding-bottom:2rem}
.hero {padding:24px 28px;border-radius:16px;margin-bottom:1rem;
       background:linear-gradient(120deg,#0f172a,#1e293b)}
.hero h1 {margin:0;color:#ffffff !important;font-size:2rem}
.hero p {margin:.4rem 0 0;color:#cbd5e1 !important}
div[data-testid="stMetric"] {background:#ffffff;border:1px solid #cbd5e1;padding:14px;border-radius:12px}
div[data-testid="stMetricLabel"] {color:#475569 !important}
div[data-testid="stMetricValue"] {color:#0f172a !important}
.legend {display:flex;flex-wrap:wrap;gap:8px 20px;padding:10px 14px;margin-bottom:8px;
         background:#ffffff;border:1px solid #cbd5e1;border-radius:10px;color:#0f172a}
.dot {display:inline-block;width:14px;height:14px;border-radius:50%;margin-right:6px;vertical-align:-2px}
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
        # Upgrade an older Lahore-only database without losing its reports.
        columns = [r["name"] for r in conn.execute("PRAGMA table_info(incidents)")]
        if "city" not in columns:
            conn.execute("ALTER TABLE incidents ADD COLUMN city TEXT NOT NULL DEFAULT 'Lahore'")


def seed_city(city):
    """Add clearly labelled demonstration reports the first time a city is opened."""
    lat, lon = CITIES[city]
    with connect_db() as conn:
        if conn.execute("SELECT COUNT(*) FROM incidents WHERE city=?", (city,)).fetchone()[0]:
            return
        demo = [
            ("Waterlogging", "standing water after rain", 0.004, 0.003, "High", "Verified", 2),
            ("Road blockage", "partial lane blockage", -0.015, -0.012, "Medium", "Reported", 5),
            ("Accident", "minor collision", 0.018, -0.008, "High", "Verified", 24),
            ("Fire", "smoke reported", -0.010, 0.016, "Critical", "Reported", 48),
        ]
        conn.executemany("""
            INSERT INTO incidents (incident_type, description, latitude, longitude,
                                   severity, status, created_at, city)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [(kind, f"Demonstration report: {text}", lat + dy, lon + dx, sev, status,
               (datetime.now() - timedelta(hours=h)).isoformat(timespec="seconds"), city)
              for kind, text, dy, dx, sev, status, h in demo])


def load_incidents(city):
    with connect_db() as conn:
        rows = conn.execute(
            "SELECT * FROM incidents WHERE city=? ORDER BY created_at DESC", (city,)
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def add_incident(city, kind, description, lat, lon, severity):
    with connect_db() as conn:
        conn.execute("""
            INSERT INTO incidents (incident_type, description, latitude, longitude,
                                   severity, status, created_at, city)
            VALUES (?, ?, ?, ?, ?, 'Reported', ?, ?)
        """, (kind, description, lat, lon, severity,
              datetime.now().isoformat(timespec="seconds"), city))


def update_status(incident_id, status):
    with connect_db() as conn:
        conn.execute("UPDATE incidents SET status=? WHERE id=?", (status, int(incident_id)))


# ---------------------- WEATHER SERVICE -----------------------

@st.cache_data(ttl=900, show_spinner=False)
def fetch_weather(latitudes, longitudes):
    """Current conditions from Open-Meteo. Failures raise, so they are not cached."""
    r = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": latitudes, "longitude": longitudes,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                   "precipitation,wind_speed_10m",
        "timezone": "Asia/Karachi",
    }, timeout=10)
    r.raise_for_status()
    return r.json()


def get_weather(city):
    try:
        return fetch_weather(*CITIES[city])["current"]
    except Exception:
        return None


def all_city_temperatures():
    data = fetch_weather(",".join(str(v[0]) for v in CITIES.values()),
                         ",".join(str(v[1]) for v in CITIES.values()))
    return pd.DataFrame([
        {"City": name, "Temperature (°C)": item["current"]["temperature_2m"]}
        for name, item in zip(CITIES, data)
    ]).sort_values("Temperature (°C)", ascending=False)


# ---------------------- HOSPITAL SEARCH -----------------------

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_hospitals(lat, lon):
    """Named hospitals within 10 km of the city centre, from OpenStreetMap."""
    query = (f'[out:json][timeout:20];nwr["amenity"="hospital"]["name"]'
             f'(around:10000,{lat},{lon});out center 40;')
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": query},
                      headers={"User-Agent": "RescueRouteAI-academic-demo"}, timeout=30)
    r.raise_for_status()
    found = {}
    for item in r.json()["elements"]:
        point = item.get("center", item)
        name = item["tags"].get("name:en") or item["tags"]["name"]
        found[name] = (point["lat"], point["lon"])
    return dict(sorted(found.items()))


# --------------------- MACHINE LEARNING -----------------------

@st.cache_resource
def train_risk_model():
    """Educational Random Forest on synthetic labels. NOT a validated forecast."""
    rng = np.random.default_rng(42)
    n = 5000
    X = pd.DataFrame({
        "rainfall_mm": rng.gamma(1.4, 2.0, n).clip(0, 25),
        "nearby_reports": rng.poisson(1.2, n).clip(0, 8),
        "historical_incident_rate": rng.gamma(1.2, 1.5, n).clip(0, 12),
        "hour": rng.integers(0, 24, n),
        "road_type_code": rng.integers(0, 4, n),
    })
    hour = X["hour"]
    score = (X["rainfall_mm"] * 1.8 + X["nearby_reports"] * 5.0 +
             X["historical_incident_rate"] * 2.1 + hour.between(7, 10) * 5 +
             hour.between(16, 20) * 4 + X["road_type_code"] * 1.3)
    labels = np.where(score >= 48, 2, np.where(score >= 24, 1, 0))
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.25, random_state=42, stratify=labels)
    model = RandomForestClassifier(n_estimators=160, max_depth=10,
                                   random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test))


# ------------------------- MAPS -------------------------------

def show_legend():
    items = "".join(
        f'<span><span class="dot" style="background:{colour}"></span>'
        f'<b>{colour_name} circle</b>: {kind}</span>'
        for kind, (colour, colour_name) in TYPE_STYLES.items())
    st.markdown(f'<div class="legend">{items}</div>', unsafe_allow_html=True)
    st.caption("Bigger circle = higher severity. Resolved reports are hidden.")


def make_map(df, city, center=None, zoom=12, route_coords=None):
    m = folium.Map(location=center or CITIES[city], zoom_start=zoom, tiles="OpenStreetMap")
    folium.Marker(CITIES[city], tooltip=f"{city} city centre",
                  icon=folium.Icon(color="blue", icon="info-sign")).add_to(m)
    for _, row in df.iterrows():
        if row["status"] == "Resolved":
            continue
        colour = TYPE_STYLES.get(row["incident_type"], TYPE_STYLES["Other"])[0]
        folium.CircleMarker(
            [row["latitude"], row["longitude"]],
            radius=SEVERITY_RADIUS.get(row["severity"], 8),
            color=colour, fill=True, fill_color=colour, fill_opacity=0.85,
            tooltip=(f"<b>{row['incident_type']}</b> ({row['severity']}, {row['status']})<br>"
                     f"{html.escape(row['description'] or '')}"),
            popup=folium.Popup(
                f"<b>{row['incident_type']}</b><br>{html.escape(row['description'] or '')}<br>"
                f"Severity: {row['severity']}<br>Status: {row['status']}", max_width=260),
        ).add_to(m)
    if route_coords:
        folium.PolyLine(route_coords, color="#16a34a", weight=6, opacity=0.9,
                        tooltip="Suggested route").add_to(m)
    return m


# --------------------- ROUTING SERVICE ------------------------

def get_route(start, end):
    """Road routes from the public OSRM demo service (it expects lon,lat)."""
    url = (f"https://router.project-osrm.org/route/v1/driving/"
           f"{start[1]},{start[0]};{end[1]},{end[0]}")
    response = requests.get(url, params={"overview": "full", "geometries": "geojson",
                                         "alternatives": "true"}, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise ValueError("No route was returned for these locations.")
    return [{
        "distance_km": r["distance"] / 1000,
        "duration_min": r["duration"] / 60,
        "coords": [(lat, lon) for lon, lat in r["geometry"]["coordinates"]],
    } for r in payload["routes"]]


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlon/2)**2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def count_nearby(coords, incidents):
    """Active incidents within about 350 m of the route points."""
    if incidents.empty:
        return 0
    return sum(
        any(haversine(i["latitude"], i["longitude"], lat, lon) <= 0.35 for lat, lon in coords)
        for _, i in incidents.iterrows())


# ------------------------ DASHBOARD ---------------------------

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_forecast(lat, lon):
    r = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": lat, "longitude": lon, "timezone": "Asia/Karachi",
        "hourly": "temperature_2m,precipitation_probability",
        "daily": "temperature_2m_max,temperature_2m_min",
        "forecast_days": 7}, timeout=10)
    r.raise_for_status()
    return r.json()


def risk_gauge(model, rain, reports):
    """0-100 index from the teaching model. Historical rate and road type are assumed."""
    now = datetime.now()
    row = pd.DataFrame([{"rainfall_mm": rain, "nearby_reports": min(reports, 8),
                         "historical_incident_rate": 2.0, "hour": now.hour,
                         "road_type_code": 2}])
    probs = model.predict_proba(row)[0]
    value = 100 * (0.5 * probs[1] + probs[2])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(value), title={"text": "Demo risk index"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#0f172a"},
               "steps": [{"range": [0, 35], "color": "#bbf7d0"},
                         {"range": [35, 70], "color": "#fde68a"},
                         {"range": [70, 100], "color": "#fecaca"}]}))
    fig.update_layout(height=300, margin=dict(l=30, r=30, t=60, b=10))
    return fig


def dashboard(city, model, incidents, active):
    st.subheader(f"{city} command dashboard")
    weather = get_weather(city)
    k = st.columns(4)
    k[0].metric("Temperature", f"{weather['temperature_2m']:.1f} °C" if weather else "Unavailable")
    k[1].metric("Active incidents", len(active))
    k[2].metric("Critical", int((active["severity"] == "Critical").sum()) if len(active) else 0)
    resolved = int((incidents["status"] == "Resolved").sum()) if len(incidents) else 0
    k[3].metric("Resolved", f"{resolved / max(len(incidents), 1):.0%}")

    left, right = st.columns(2)
    rain = weather["precipitation"] if weather else 0.0
    left.plotly_chart(risk_gauge(model, rain, len(active)), use_container_width=True)
    if not weather:
        left.caption("Weather unavailable: rainfall is treated as zero.")
    if len(active):
        fig = px.pie(active, names="incident_type", color="incident_type", hole=0.55,
                     color_discrete_map={k: v[0] for k, v in TYPE_STYLES.items()},
                     title="Active incidents by type")
        fig.update_layout(height=300)
        right.plotly_chart(fig, use_container_width=True)

    st.markdown("#### What is happening in " + city)
    if st.toggle("Show density heatmap instead", key="heat_on"):
        st.caption("Heatmap colours show how crowded reports are (blue = low, red = high), not their type.")
        m = folium.Map(location=CITIES[city], zoom_start=13, tiles="OpenStreetMap")
        if len(active):
            HeatMap(active[["latitude", "longitude"]].values.tolist(), radius=35, blur=25).add_to(m)
        st_folium(m, key=f"heat_{city}", height=420, use_container_width=True, returned_objects=[])
    else:
        show_legend()
        st.caption("Point at a circle for a summary, or click it for full details.")
        st_folium(make_map(incidents, city, zoom=13), key=f"dash_{city}", height=420,
                  use_container_width=True, returned_objects=[])

    try:
        data = fetch_forecast(*CITIES[city])
        hourly = pd.DataFrame(data["hourly"]).head(48)
        daily = pd.DataFrame(data["daily"]).rename(columns={
            "temperature_2m_max": "High", "temperature_2m_min": "Low"})
        a, b = st.columns(2)
        a.plotly_chart(px.area(hourly, x="time", y="precipitation_probability",
                               title="Rain chance, today and tomorrow (%)"), use_container_width=True)
        b.plotly_chart(px.line(daily, x="time", y=["High", "Low"], markers=True,
                               title="7-day temperature (°C)"), use_container_width=True)
    except Exception:
        st.warning("Forecast is unavailable right now.")


def pakistan_view():
    st.subheader("Pakistan city view")
    try:
        temps = all_city_temperatures()
    except Exception as e:
        st.error(f"Could not load city temperatures: {e}")
        return
    hot, cold = temps.iloc[0], temps.iloc[-1]
    a, b, c = st.columns(3)
    a.metric(f"Warmest: {hot['City']}", f"{hot['Temperature (°C)']:.1f} °C")
    b.metric(f"Coldest: {cold['City']}", f"{cold['Temperature (°C)']:.1f} °C")
    c.metric("National city average", f"{temps['Temperature (°C)'].mean():.1f} °C")
    m = folium.Map(location=(30.4, 69.4), zoom_start=5)
    for _, row in temps.iterrows():
        t = row["Temperature (°C)"]
        colour = "#2563eb" if t < 10 else "#16a34a" if t < 22 else "#f59e0b" if t < 32 else "#dc2626"
        folium.CircleMarker(CITIES[row["City"]], radius=10, color=colour, fill=True,
                            fill_opacity=0.9, tooltip=f"{row['City']}: {t:.1f} °C").add_to(m)
    st.caption("Blue below 10 °C, green 10 to 22, orange 22 to 32, red 32 and above.")
    st_folium(m, key="pakistan", height=500, use_container_width=True, returned_objects=[])
    fig = px.bar(temps, x="City", y="Temperature (°C)", color="Temperature (°C)",
                 color_continuous_scale="RdYlBu_r")
    st.plotly_chart(fig, use_container_width=True)


# --------------------------- APP ------------------------------

init_db()
model, model_accuracy = train_risk_model()

def blank():
    pass


def nav_page(title, slug, icon, default=False):
    return st.Page(blank, title=title, url_path=slug, icon=icon, default=default)


current = st.navigation({
    "Monitor": [nav_page("Dashboard", "dashboard", "📊", True),
                nav_page("Pakistan View", "pakistan", "🇵🇰"),
                nav_page("Overview", "overview", "🏙️"),
                nav_page("Live Incident Map", "map", "🗺️"),
                nav_page("Analytics", "analytics", "📈")],
    "Respond": [nav_page("Report Incident", "report", "📝"),
                nav_page("Route Intelligence", "routes", "🚑"),
                nav_page("Incident Control", "control", "🛠️")],
    "More": [nav_page("AI Risk Prediction", "risk", "🤖"),
             nav_page("About", "about", "ℹ️")],
})
current.run()
page = current.title

with st.sidebar:
    st.markdown("## 🚨 RescueRoute AI")
    city = st.selectbox("Select city", list(CITIES))
    st.divider()
    st.caption("Academic decision-support prototype")

seed_city(city)
city_lat, city_lon = CITIES[city]
incidents = load_incidents(city)
active = incidents[incidents["status"] != "Resolved"] if not incidents.empty else incidents

st.markdown(f"""
<div class="hero">
  <h1>RescueRoute AI</h1>
  <p>Emergency reporting, live temperature and risk-aware routes for {city}, Pakistan</p>
</div>
""", unsafe_allow_html=True)

if page == "Dashboard":
    dashboard(city, model, incidents, active)

elif page == "Pakistan View":
    pakistan_view()

elif page == "Overview":
    st.subheader(f"{city} overview")
    weather = get_weather(city)
    if weather:
        w = st.columns(5)
        w[0].metric("Temperature", f"{weather['temperature_2m']:.1f} °C")
        w[1].metric("Feels like", f"{weather['apparent_temperature']:.1f} °C")
        w[2].metric("Humidity", f"{weather['relative_humidity_2m']:.0f}%")
        w[3].metric("Precipitation", f"{weather['precipitation']:.1f} mm")
        w[4].metric("Wind", f"{weather['wind_speed_10m']:.1f} km/h")
        st.caption(f"Open-Meteo, as of {weather['time'].replace('T', ' ')} (Pakistan time)")
    else:
        st.warning("Weather is unavailable. Check your internet connection and reload.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Active incidents", len(active))
    c2.metric("High / critical", int(active["severity"].isin(["High", "Critical"]).sum()) if not active.empty else 0)
    c3.metric("Total reports", len(incidents))
    show_legend()
    st_folium(make_map(incidents, city), key=f"overview_{city}", height=470,
              use_container_width=True, returned_objects=[])
    if st.button("Compare temperature of all cities"):
        try:
            st.plotly_chart(px.bar(all_city_temperatures(), x="City", y="Temperature (°C)"),
                            use_container_width=True)
        except Exception as e:
            st.error(f"Could not load city temperatures: {e}")

elif page == "Live Incident Map":
    st.subheader(f"{city} incident map")
    show_legend()
    st_folium(make_map(incidents, city), key=f"live_{city}", height=620,
              use_container_width=True, returned_objects=[])

elif page == "Report Incident":
    st.subheader(f"Report an incident in {city}")
    if "saved" in st.session_state:
        st.success(st.session_state.pop("saved"))
    with st.form("incident_form", clear_on_submit=True):
        a, b = st.columns(2)
        with a:
            kind = st.selectbox("Incident type", list(TYPE_STYLES))
            severity = st.selectbox("Initial severity", list(SEVERITY_RADIUS), index=1)
            lat = st.number_input("Latitude", city_lat - 0.35, city_lat + 0.35, city_lat,
                                  format="%.6f", key=f"report_lat_{city}")
        with b:
            description = st.text_area("Description", placeholder="Describe what you observed...")
            lon = st.number_input("Longitude", city_lon - 0.35, city_lon + 0.35, city_lon,
                                  format="%.6f", key=f"report_lon_{city}")
        if st.form_submit_button("Submit report", type="primary", use_container_width=True):
            if not description.strip():
                st.error("Please add a short description.")
            else:
                add_incident(city, kind, description.strip(), lat, lon, severity)
                st.session_state["saved"] = "Report saved. It awaits verification."
                st.rerun()

elif page == "Route Intelligence":
    st.subheader(f"Risk-aware route to a hospital in {city}")
    if city == "Lahore":
        hospitals = LAHORE_HOSPITALS
    else:
        try:
            with st.spinner("Finding hospitals..."):
                hospitals = fetch_hospitals(city_lat, city_lon)
        except Exception:
            hospitals = {}
            st.warning("Hospital search is unavailable. Enter destination coordinates instead.")
    c1, c2 = st.columns(2)
    with c1:
        start_lat = st.number_input("Start latitude", value=city_lat, format="%.6f", key=f"start_lat_{city}")
        start_lon = st.number_input("Start longitude", value=city_lon, format="%.6f", key=f"start_lon_{city}")
    with c2:
        destination = st.selectbox("Destination", list(hospitals) + ["Custom coordinates"],
                                   key=f"dest_{city}")
        if destination == "Custom coordinates":
            end_lat = st.number_input("End latitude", value=city_lat + 0.02, format="%.6f", key=f"end_lat_{city}")
            end_lon = st.number_input("End longitude", value=city_lon + 0.02, format="%.6f", key=f"end_lon_{city}")
        else:
            end_lat, end_lon = hospitals[destination]
    if st.button("Calculate routes", type="primary"):
        try:
            with st.spinner("Requesting road routes..."):
                routes = get_route((start_lat, start_lon), (end_lat, end_lon))
            for number, route in enumerate(routes, start=1):
                route["number"] = number
                route["nearby"] = count_nearby(route["coords"], active)
            best = min(routes, key=lambda r: (r["nearby"], r["duration_min"]))
            st.success(f"Suggested: Route {best['number']} (fewest nearby reports, then shortest time).")
            st.dataframe(pd.DataFrame([{
                "Route": r["number"],
                "Distance (km)": round(r["distance_km"], 2),
                "Estimated time (min)": round(r["duration_min"], 1),
                "Nearby active reports": r["nearby"],
            } for r in routes]), use_container_width=True, hide_index=True)
            show_legend()
            route_map = make_map(incidents, city, center=(start_lat, start_lon),
                                 route_coords=best["coords"])
            folium.Marker((start_lat, start_lon), tooltip="Start",
                          icon=folium.Icon(color="green")).add_to(route_map)
            folium.Marker((end_lat, end_lon), tooltip=destination,
                          icon=folium.Icon(color="red", icon="plus-sign")).add_to(route_map)
            st_folium(route_map, key=f"route_{city}", height=520,
                      use_container_width=True, returned_objects=[])
            st.warning("Academic demo, not an emergency navigation service.")
        except Exception as e:
            st.error(f"Route service could not complete the request: {e}")

elif page == "AI Risk Prediction":
    st.subheader(f"Hazard-risk assessment for {city}")
    st.warning("Educational model trained on synthetic data. Not a real emergency forecast.")
    st.caption(f"Model test accuracy on synthetic labels: {model_accuracy:.1%}")
    weather = get_weather(city)
    live_rain = min(round((weather or {}).get("precipitation", 0) * 2) / 2, 25.0)
    c1, c2 = st.columns(2)
    with c1:
        rainfall = st.slider("Rainfall (mm)", 0.0, 25.0, float(live_rain), 0.5, key=f"rain_{city}")
        reports = st.slider("Nearby incident reports", 0, 8, 1)
        historical = st.slider("Historical incident rate (relative index)", 0.0, 12.0, 2.0, 0.5)
    with c2:
        hour = st.slider("Hour of day", 0, 23, datetime.now().hour)
        roads = ["Local", "Collector", "Arterial", "Major"]
        road_type = st.selectbox("Road category", roads, index=1)
    if st.button("Predict risk level", type="primary"):
        row = pd.DataFrame([{
            "rainfall_mm": rainfall, "nearby_reports": reports,
            "historical_incident_rate": historical, "hour": hour,
            "road_type_code": roads.index(road_type)}])
        probs = model.predict_proba(row)[0]
        names = ["Low", "Medium", "High"]
        st.markdown(f"### Predicted category: **{names[int(np.argmax(probs))]}**")
        st.plotly_chart(px.bar(x=names, y=probs, labels={"x": "Risk", "y": "Probability"}),
                        use_container_width=True)

elif page == "Incident Control":
    st.subheader(f"Incident control: {city}")
    if incidents.empty:
        st.info("No incidents available.")
    else:
        st.dataframe(incidents, use_container_width=True, hide_index=True)
        selected = st.selectbox("Select incident ID", incidents["id"].tolist())
        new_status = st.selectbox("Update status", ["Reported", "Verified", "Resolved"])
        if st.button("Update incident status", type="primary"):
            update_status(selected, new_status)
            st.rerun()

elif page == "Analytics":
    st.subheader(f"Incident analytics: {city}")
    if incidents.empty:
        st.info("No data to analyse.")
    else:
        colours = {kind: style[0] for kind, style in TYPE_STYLES.items()}
        c1, c2 = st.columns(2)
        counts = incidents.groupby("incident_type").size().reset_index(name="Reports")
        c1.plotly_chart(px.bar(counts, x="incident_type", y="Reports", color="incident_type",
                               color_discrete_map=colours, title="Reports by type"),
                        use_container_width=True)
        severity_counts = incidents.groupby("severity").size().reset_index(name="Reports")
        c2.plotly_chart(px.pie(severity_counts, names="severity", values="Reports",
                               title="Severity distribution"), use_container_width=True)
        dates = pd.to_datetime(incidents["created_at"]).dt.date
        trend = dates.value_counts().sort_index().rename_axis("date").reset_index(name="Reports")
        st.plotly_chart(px.line(trend, x="date", y="Reports", markers=True,
                                title="Reporting trend"), use_container_width=True)

elif page == "About":
    st.subheader("About RescueRoute AI")
    st.write("""
    An academic decision-support prototype for cities of Pakistan. It helps people report
    road hazards and emergencies, see them on a map, check live temperature and weather,
    compare routes to hospitals and explore a teaching risk model.
    """)
    st.markdown("""
    **Tools:** Streamlit, SQLite, scikit-learn, Folium/OpenStreetMap, OSRM, Open-Meteo, Plotly.

    **Limitations:** sample incidents are demonstrations, training labels are synthetic,
    and route checks only use reports saved in this database.
    """)

st.divider()
st.caption("RescueRoute AI · Academic prototype · Verify all emergency information independently.")
