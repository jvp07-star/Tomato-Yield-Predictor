import io
import os
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import torch
import torchvision.models as models
from PIL import Image

# -------------------------------------------------------------------
# YieldVision | Tomato crop monitoring dashboard
# -------------------------------------------------------------------
st.set_page_config(
    page_title="YieldVision | Crop Intelligence",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "tomato_image_yield_model.joblib")
WEATHER_TIMEOUT = 18

# Premium dark dashboard styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#07111f; --panel:#101e30; --panel2:#14243a; --line:rgba(148,163,184,.16); --muted:#93a4b8; --lime:#b8f36b; --cyan:#65d9e8; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 8% 0%, rgba(39,91,80,.25), transparent 35%), linear-gradient(145deg,#07111f 0%,#0b1727 55%,#0a1422 100%); color:#eef5fb; }
[data-testid="stHeader"] { background:rgba(7,17,31,.7); }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
.hero { padding:1.6rem 1.8rem; border:1px solid rgba(184,243,107,.22); border-radius:22px; background:linear-gradient(110deg,rgba(20,45,48,.94),rgba(16,30,48,.96) 60%,rgba(25,42,62,.9)); box-shadow:0 18px 60px rgba(0,0,0,.22); margin-bottom:1.2rem; }
.eyebrow { color:var(--lime); font-size:.72rem; letter-spacing:.19em; text-transform:uppercase; font-weight:700; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:2.55rem; line-height:1.05; font-weight:700; color:#f4f8fb; margin:.45rem 0; }
.hero-copy { color:#a9bacb; font-size:1rem; max-width:760px; }
.pill { display:inline-block; border:1px solid rgba(184,243,107,.3); color:#d7f8ad; border-radius:999px; padding:.32rem .7rem; font-size:.75rem; background:rgba(184,243,107,.08); margin-right:.35rem; }
.panel { border:1px solid var(--line); border-radius:17px; padding:1rem 1.1rem; background:linear-gradient(145deg,rgba(19,35,54,.92),rgba(13,27,44,.92)); }
.small-label { color:#91a4b9; font-size:.75rem; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
.big-value { font-family:'Space Grotesk',sans-serif; color:#f4f8fb; font-size:1.8rem; font-weight:700; }
.muted { color:#91a4b9; font-size:.86rem; }
div[data-testid="stMetric"] { background:rgba(18,35,54,.82); border:1px solid var(--line); border-radius:15px; padding:14px 16px; }
div[data-testid="stMetricLabel"] { color:#9aadc1; }
div[data-testid="stMetricValue"] { color:#f3f8fb; font-family:'Space Grotesk',sans-serif; }
.stButton>button { border-radius:11px; border:1px solid rgba(184,243,107,.38); background:linear-gradient(100deg,#b8f36b,#8edc73); color:#102016; font-weight:700; min-height:2.8rem; }
.stButton>button:hover { border-color:#d8ff9e; color:#07111f; box-shadow:0 0 22px rgba(184,243,107,.18); }
.stTabs [data-baseweb="tab-list"] { gap:8px; background:rgba(15,29,46,.8); padding:7px; border:1px solid var(--line); border-radius:14px; }
.stTabs [data-baseweb="tab"] { border-radius:10px; color:#b7c6d5; }
.stTabs [aria-selected="true"] { background:#20364b; color:#d9f8b3; }
section[data-testid="stSidebar"] { background:#091523; border-right:1px solid var(--line); }
section[data-testid="stSidebar"] * { color:#dce7f1; }
hr { border-color:var(--line); }
[data-testid="stFileUploader"] { border:1px dashed rgba(184,243,107,.4); border-radius:15px; background:rgba(184,243,107,.035); padding:.5rem; }
div[data-testid="stAlert"] { border-radius:13px; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the vision model…")
def load_models():
    weights = models.EfficientNet_B0_Weights.DEFAULT
    vision = models.efficientnet_b0(weights=weights)
    vision.classifier = torch.nn.Identity()
    vision.eval()
    regressor = joblib.load(MODEL_PATH)
    return vision, weights.transforms(), regressor


def predict_image(image, vision, preprocess, regressor):
    tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        features = vision(tensor).cpu().numpy()
    return max(0.0, float(regressor.predict(features)[0]))


@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(city):
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo = requests.get(
        geo_url,
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=WEATHER_TIMEOUT,
    )
    geo.raise_for_status()
    places = geo.json().get("results", [])
    if not places:
        raise ValueError("Location not found. Try a city name such as Bengaluru, Pune or Nashik.")
    place = places[0]
    forecast_url = "https://api.open-meteo.com/v1/forecast"
    response = requests.get(
        forecast_url,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
            "hourly": "relative_humidity_2m",
            "forecast_days": 7,
            "timezone": "auto",
        },
        timeout=WEATHER_TIMEOUT,
    )
    response.raise_for_status()
    return place, response.json()


def weather_frame(payload):
    daily = payload.get("daily", {})
    frame = pd.DataFrame({
        "Date": pd.to_datetime(daily.get("time", [])),
        "Max temperature (°C)": daily.get("temperature_2m_max", []),
        "Min temperature (°C)": daily.get("temperature_2m_min", []),
        "Rain (mm)": daily.get("precipitation_sum", []),
        "Rain chance (%)": daily.get("precipitation_probability_max", []),
        "Wind (km/h)": daily.get("wind_speed_10m_max", []),
    })
    return frame


def style_chart(fig, height=320):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c4d1de", family="DM Sans"),
        margin=dict(l=12, r=12, t=24, b=12),
        legend=dict(orientation="h", y=1.12, x=0),
        xaxis=dict(showgrid=False, linecolor="rgba(148,163,184,.15)"),
        yaxis=dict(gridcolor="rgba(148,163,184,.12)", zeroline=False),
        hoverlabel=dict(bgcolor="#14243a", font_color="#f4f8fb"),
    )
    return fig


# Session-scoped monitoring log. Download CSV to retain records between sessions.
if "monitoring_log" not in st.session_state:
    st.session_state.monitoring_log = []
if "weather_cache" not in st.session_state:
    st.session_state.weather_cache = None
if "last_batch_results" not in st.session_state:
    st.session_state.last_batch_results = []

# Sidebar
with st.sidebar:
    st.markdown("## 🍅 YieldVision")
    st.caption("CROP INTELLIGENCE CONSOLE")
    st.markdown("---")
    st.markdown("### Monitoring setup")
    location = st.text_input("Farm location in India", value="Bengaluru, Karnataka")
    st.caption("Use a city or district name for local weather context.")
    if st.button("↻ Refresh weather", use_container_width=True):
        try:
            place, payload = get_weather(location)
            st.session_state.weather_cache = (place, payload)
            st.success(f"Weather loaded for {place['name']}, {place.get('admin1', '')}")
        except Exception as exc:
            st.error(f"Weather unavailable: {exc}")
    st.markdown("---")
    st.markdown("**Data status**")
    st.caption("Vision model: EfficientNet-B0")
    st.caption("Yield estimator: Ridge Regression")
    st.caption(f"Images logged this session: {len(st.session_state.monitoring_log)}")
    st.markdown("---")
    st.caption("Experimental decision-support prototype • Not an agronomic guarantee")

# Header
st.markdown("""
<div class="hero">
  <div class="eyebrow">FIELD INTELLIGENCE · INDIA EDITION</div>
  <div class="hero-title">See the crop.<br><span style="color:#b8f36b">Track the yield.</span></div>
  <div class="hero-copy">A visual monitoring workspace for tomato growers. Analyse repeated crop photographs, follow estimated yield signals over time, and view local Indian weather alongside your crop observations.</div>
  <div style="margin-top:1rem"><span class="pill">MULTI-IMAGE ANALYSIS</span><span class="pill">YIELD TREND MONITORING</span><span class="pill">INDIAN WEATHER CONTEXT</span></div>
</div>
""", unsafe_allow_html=True)

log = pd.DataFrame(st.session_state.monitoring_log)
if not log.empty:
    log["Capture date"] = pd.to_datetime(log["Capture date"])

# Top KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Photos analysed", len(log))
k2.metric("Latest estimate", f"{log.iloc[-1]['Estimated yield']:.1f}" if not log.empty else "—", help="Model estimate in the dataset's recorded yield units.")
k3.metric("Monitoring dates", log["Capture date"].nunique() if not log.empty else 0)
if len(log) >= 2:
    delta = log.iloc[-1]["Estimated yield"] - log.iloc[-2]["Estimated yield"]
    k4.metric("Change vs previous photo", f"{delta:+.1f}")
else:
    k4.metric("Change vs previous photo", "—")

tab_overview, tab_analyse, tab_trends, tab_weather, tab_about = st.tabs([
    "◈  Overview", "＋  Analyse photos", "⌁  Yield timeline", "☼  India weather", "ⓘ  Model notes"
])

with tab_overview:
    left, right = st.columns([1.55, 1])
    with left:
        st.markdown("### Yield signal")
        if len(log):
            daily = log.groupby("Capture date", as_index=False)["Estimated yield"].mean().sort_values("Capture date")
            fig = px.area(
                daily, x="Capture date", y="Estimated yield",
                markers=True, color_discrete_sequence=["#b8f36b"],
            )
            fig.update_traces(line=dict(width=3), fillcolor="rgba(184,243,107,.12)")
            st.plotly_chart(style_chart(fig, 350), use_container_width=True)
            st.caption("Daily mean of image-based estimates. A change can reflect image angle, lighting, growth stage or model variation—not necessarily a measured change in harvested yield.")
        else:
            st.markdown('<div class="panel"><div class="small-label">Your monitoring timeline starts here</div><div class="big-value">No crop observations yet</div><p class="muted">Upload a dated batch of crop photographs in Analyse photos. Each analysed image becomes an observation on your timeline.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown("### Field conditions")
        if st.session_state.weather_cache:
            place, payload = st.session_state.weather_cache
            wf = weather_frame(payload)
            if len(wf):
                today = wf.iloc[0]
                st.markdown(f'<div class="panel"><div class="small-label">{place["name"]}, {place.get("admin1", "India")}</div><div class="big-value">{today["Max temperature (°C)"]:.1f}°C <span style="font-size:1rem;color:#91a4b9">day high</span></div><p class="muted">Low {today["Min temperature (°C)"]:.1f}°C · Rain {today["Rain (mm)"]:.1f} mm · Humidity and forecast details in Weather tab.</p></div>', unsafe_allow_html=True)
                st.plotly_chart(style_chart(px.bar(wf, x="Date", y="Rain (mm)", color_discrete_sequence=["#65d9e8"]), 220), use_container_width=True)
            else:
                st.info("No daily forecast returned.")
        else:
            st.markdown('<div class="panel"><div class="small-label">Weather not connected</div><div class="big-value">Choose your farm location</div><p class="muted">Use Refresh weather in the sidebar to load local forecast conditions.</p></div>', unsafe_allow_html=True)
    st.markdown("### Recent observations")
    if not log.empty:
        view = log.sort_values("Capture date", ascending=False)[["Capture date", "Image", "Estimated yield"]].head(8)
        st.dataframe(view, use_container_width=True, hide_index=True)
        csv = log.to_csv(index=False).encode("utf-8")
        st.download_button("↓ Download monitoring history (CSV)", csv, "yieldvision_monitoring_history.csv", "text/csv")
    else:
        st.caption("Your recent image observations will appear here.")

with tab_analyse:
    st.markdown("### Add a monitoring observation")
    st.write("Upload one or more photographs captured on the same date. For a meaningful timeline, repeat this process at regular intervals using similar camera angles and lighting.")
    c1, c2 = st.columns([1, 1])
    with c1:
        capture_date = st.date_input("Photograph capture date", value=date.today(), key="capture_date")
        batch_name = st.text_input("Batch / plot label (optional)", placeholder="e.g. Greenhouse A · Row 2")
    with c2:
        uploaded_files = st.file_uploader(
            "Drop tomato crop photographs here",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            help="Select multiple photographs from the same monitoring session.",
            key="multi_crop_upload",
        )
    if uploaded_files:
        st.caption(f"{len(uploaded_files)} photograph(s) selected")
        preview_cols = st.columns(min(4, len(uploaded_files)))
        for idx, file in enumerate(uploaded_files[:4]):
            with preview_cols[idx]:
                st.image(file, caption=file.name, use_container_width=True)
        if len(uploaded_files) > 4:
            st.caption(f"+ {len(uploaded_files) - 4} more selected")
    if st.button("Analyse selected photographs", type="primary", disabled=not uploaded_files, use_container_width=True):
        try:
            vision, preprocess, regressor = load_models()
            progress = st.progress(0, text="Preparing image analysis…")
            new_rows = []
            for idx, file in enumerate(uploaded_files):
                image = Image.open(file).convert("RGB")
                prediction = predict_image(image, vision, preprocess, regressor)
                new_rows.append({
                    "Capture date": capture_date.isoformat(),
                    "Batch": batch_name.strip() or "Unlabelled plot",
                    "Image": file.name,
                    "Estimated yield": round(prediction, 2),
                })
                progress.progress((idx + 1) / len(uploaded_files), text=f"Analysed {idx + 1} of {len(uploaded_files)} photographs")
            st.session_state.monitoring_log.extend(new_rows)
            st.session_state.last_batch_results = new_rows
            progress.empty()
            st.success(f"Successfully analysed {len(new_rows)} photograph(s). Your monitoring timeline has been updated.")
            # Re-run the whole script so Overview and Yield Timeline rebuild
            # their dataframes from the newly updated session-state log.
            st.rerun()
        except Exception as exc:
            st.error(f"Image analysis failed: {exc}")

    # Keep the most recent predictions visible on this page after analysis.
    if st.session_state.last_batch_results:
        st.markdown("### Latest yield predictions")
        st.caption("These are the model's image-based estimates for the photographs just analysed.")
        batch_results = pd.DataFrame(st.session_state.last_batch_results)
        result_cols = st.columns(min(3, len(batch_results)))
        for idx, row in batch_results.iterrows():
            with result_cols[idx % len(result_cols)]:
                st.metric(
                    label=row["Image"],
                    value=f'{row["Estimated yield"]:.2f}',
                    help="Estimated average recorded yield per plant, in the dataset's recorded yield units.",
                )
        st.dataframe(
            batch_results[["Capture date", "Batch", "Image", "Estimated yield"]],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "↓ Download latest predictions (CSV)",
            batch_results.to_csv(index=False).encode("utf-8"),
            "yieldvision_latest_predictions.csv",
            "text/csv",
            key="download_latest_predictions",
        )
    st.info("Interpretation note: the model estimates average recorded yield per plant from a group photograph. It does not count blossoms, identify individual plants, or measure fruit weight directly.")

with tab_trends:
    st.markdown("### Crop performance over time")
    if log.empty:
        st.info("Analyse photographs from at least one monitoring date to begin building your timeline.")
    else:
        daily = log.groupby("Capture date", as_index=False).agg(
            **{"Mean image estimate": ("Estimated yield", "mean"),
               "Lowest image estimate": ("Estimated yield", "min"),
               "Highest image estimate": ("Estimated yield", "max"),
               "Photographs": ("Image", "count")}
        ).sort_values("Capture date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily["Capture date"], y=daily["Mean image estimate"],
            mode="lines+markers", name="Daily mean estimate",
            line=dict(color="#b8f36b", width=3), marker=dict(size=9),
        ))
        fig.add_trace(go.Scatter(
            x=list(daily["Capture date"]) + list(daily["Capture date"][::-1]),
            y=list(daily["Highest image estimate"]) + list(daily["Lowest image estimate"][::-1]),
            fill="toself", fillcolor="rgba(101,217,232,.10)",
            line=dict(color="rgba(0,0,0,0)"), name="Image estimate range",
        ))
        st.plotly_chart(style_chart(fig, 390), use_container_width=True)
        st.caption("The shaded band shows variation among photographs captured on each date. It is not a statistical confidence interval.")
        if daily["Capture date"].nunique() >= 3:
            x = (daily["Capture date"] - daily["Capture date"].min()).dt.days.to_numpy(dtype=float)
            y = daily["Mean image estimate"].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x, y, 1)
            direction = "rising" if slope > 0 else "falling" if slope < 0 else "stable"
            st.metric("Observed image-estimate direction", direction.title(), f"{slope:+.2f} units/day")
            st.warning("A simple descriptive trend is shown from your uploaded observations. It is not a validated future-yield forecast. More dates, consistent photographs and harvest ground-truth are needed before forecasting crop yield.")
        else:
            st.info("Add observations on at least three different dates to calculate a descriptive trend line. Keep camera position and image conditions as consistent as possible.")
        st.dataframe(daily, use_container_width=True, hide_index=True)

        st.markdown("### Export complete monitoring timeline")
        st.caption("Download every observation currently recorded in this session, including all analysed photographs and their dates, plot labels and yield estimates.")
        timeline_csv = log.sort_values("Capture date").to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "↓ Download entire timeline (CSV)",
            timeline_csv,
            "yieldvision_entire_monitoring_timeline.csv",
            "text/csv",
            key="download_entire_timeline",
            use_container_width=True,
        )

        if st.button("Clear this session's monitoring history"):
            st.session_state.monitoring_log = []
            st.rerun()

with tab_weather:
    st.markdown("### Weather intelligence for Indian growing locations")
    st.write("Load a local seven-day forecast to review temperature, rainfall and wind conditions alongside your crop observations.")
    if st.session_state.weather_cache:
        place, payload = st.session_state.weather_cache
        wf = weather_frame(payload)
        st.markdown(f"**{place['name']}, {place.get('admin1', '')}, {place.get('country', 'India')}** · Forecast timezone: {payload.get('timezone', 'local')}")
        if len(wf):
            a, b, c = st.columns(3)
            a.metric("Next-day high", f"{wf.iloc[0]['Max temperature (°C)']:.1f} °C")
            b.metric("Next-day rainfall", f"{wf.iloc[0]['Rain (mm)']:.1f} mm")
            c.metric("Rain probability", f"{wf.iloc[0]['Rain chance (%)']:.0f}%")
            temp_fig = go.Figure()
            temp_fig.add_trace(go.Scatter(x=wf["Date"], y=wf["Max temperature (°C)"], name="Daily high", line=dict(color="#ffb86b", width=3)))
            temp_fig.add_trace(go.Scatter(x=wf["Date"], y=wf["Min temperature (°C)"], name="Daily low", line=dict(color="#65d9e8", width=3)))
            st.plotly_chart(style_chart(temp_fig, 300), use_container_width=True)
            rain_fig = px.bar(wf, x="Date", y="Rain (mm)", color_discrete_sequence=["#65d9e8"])
            st.plotly_chart(style_chart(rain_fig, 250), use_container_width=True)
            st.dataframe(wf, use_container_width=True, hide_index=True)
            st.download_button("↓ Download weather forecast (CSV)", wf.to_csv(index=False).encode("utf-8"), "yieldvision_local_weather.csv", "text/csv")
        st.caption("Weather source: Open-Meteo forecast service. Forecast values are location-level model estimates, not on-farm sensor readings.")
    else:
        st.info("Enter an Indian city or district in the sidebar and select Refresh weather to load its forecast.")
    st.warning("Weather is displayed as contextual decision-support only. The current image regression model does not accept weather variables, and its yield estimate is not adjusted for Indian weather. A weather-conditioned yield model requires matched historical weather, crop-stage and measured-yield training records.")

with tab_about:
    st.markdown("### What the current model does")
    st.markdown("""
    **Image pipeline**
    1. EfficientNet-B0 extracts a 1,280-dimensional visual feature vector.
    2. A fitted StandardScaler transforms the features.
    3. Ridge Regression estimates average recorded yield per plant.
    
    **What this dashboard adds**
    - Batch analysis of multiple photographs.
    - A session monitoring log with capture dates and plot labels.
    - Daily average, range and descriptive trend visualisations.
    - Indian city-level seven-day weather context.
    - CSV exports for image observations and weather data.
    """)
    st.markdown("### Evaluation caution")
    st.write("A preliminary four-group comparison previously produced MAE 18.09, RMSE 19.14 and R² 0.9927. This small group-level result is not a confirmed independent generalisation score and should not be presented as a percentage accuracy.")
    st.write("The current model was trained on group photographs and recorded group-average labels. It is an experimental prototype, not a validated agronomic forecasting system.")
    st.markdown("### Next research milestone")
    st.write("Build a weather-conditioned model using aligned image observations, crop stage, location, historical temperature, humidity, rainfall, radiation, irrigation/soil conditions and measured harvest outcomes across Indian growing seasons.")

st.markdown("---")
st.markdown('<div style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;color:#71849a;font-size:.78rem"><span>YIELDVISION · TOMATO CROP MONITORING</span><span>Experimental AI decision-support prototype</span></div>', unsafe_allow_html=True)
