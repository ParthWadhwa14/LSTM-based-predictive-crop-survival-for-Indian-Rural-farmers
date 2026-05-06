from datetime import datetime, timedelta, time
import os
import sys

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.interface import predict_rul, species_k_data


def get_config_value(secret_name, env_name=None, default=None):
    try:
        value = st.secrets.get(secret_name)
    except Exception:
        value = None

    if value:
        return value

    return os.getenv(env_name or secret_name, default)


API_KEY = get_config_value("weather_api", "WEATHER_API_KEY")
GEMINI_API_KEY = get_config_value("gemini_api", "GEMINI_API_KEY")
GEMINI_MODEL = get_config_value("GEMINI_MODEL", default="gemini-2.5-flash")
WEATHER_BASE_URL = "http://api.weatherapi.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


st.set_page_config(page_title="Crop Shelf Life Predictor", page_icon="🌾")

LANGUAGES = {
    "English": "English",
    "हिन्दी": "Hindi",
    "ਪੰਜਾਬੀ": "Punjabi",
    "বাংলা": "Bengali",
    "मराठी": "Marathi",
    "ગુજરાતી": "Gujarati",
    "தமிழ்": "Tamil",
    "తెలుగు": "Telugu",
    "ಕನ್ನಡ": "Kannada",
    "മലയാളം": "Malayalam",
    "ଓଡ଼ିଆ": "Odia",
    "অসমীয়া": "Assamese",
    "اردو": "Urdu",
}

selected_language_label = st.sidebar.selectbox("Language / भाषा", list(LANGUAGES.keys()))
selected_language = LANGUAGES[selected_language_label]

if "farm_location" not in st.session_state:
    st.session_state.farm_location = "Delhi"


@st.cache_data(ttl=86400)
def translate_text(text, target_language):
    if target_language == "English" or not GEMINI_API_KEY:
        return text

    prompt = (
        f"Translate this crop shelf-life app text into {target_language}. "
        "Return only the translated text. Preserve numbers, dates, units, and punctuation. "
        f"Text: {text}"
    )
    url = f"{GEMINI_BASE_URL}/models/{GEMINI_MODEL}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 120,
        },
    }

    try:
        response = requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": GEMINI_API_KEY,
            },
            json=payload,
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return text


def t(text):
    return translate_text(text, selected_language)


INDIA_MAP_LOCATIONS = [
    {"name": "Delhi", "state": "Delhi", "lat": 28.6139, "lon": 77.2090},
    {"name": "Ludhiana", "state": "Punjab", "lat": 30.9010, "lon": 75.8573},
    {"name": "Amritsar", "state": "Punjab", "lat": 31.6340, "lon": 74.8723},
    {"name": "Hisar", "state": "Haryana", "lat": 29.1492, "lon": 75.7217},
    {"name": "Karnal", "state": "Haryana", "lat": 29.6857, "lon": 76.9905},
    {"name": "Jaipur", "state": "Rajasthan", "lat": 26.9124, "lon": 75.7873},
    {"name": "Jodhpur", "state": "Rajasthan", "lat": 26.2389, "lon": 73.0243},
    {"name": "Ahmedabad", "state": "Gujarat", "lat": 23.0225, "lon": 72.5714},
    {"name": "Surat", "state": "Gujarat", "lat": 21.1702, "lon": 72.8311},
    {"name": "Mumbai", "state": "Maharashtra", "lat": 19.0760, "lon": 72.8777},
    {"name": "Pune", "state": "Maharashtra", "lat": 18.5204, "lon": 73.8567},
    {"name": "Nagpur", "state": "Maharashtra", "lat": 21.1458, "lon": 79.0882},
    {"name": "Lucknow", "state": "Uttar Pradesh", "lat": 26.8467, "lon": 80.9462},
    {"name": "Kanpur", "state": "Uttar Pradesh", "lat": 26.4499, "lon": 80.3319},
    {"name": "Patna", "state": "Bihar", "lat": 25.5941, "lon": 85.1376},
    {"name": "Ranchi", "state": "Jharkhand", "lat": 23.3441, "lon": 85.3096},
    {"name": "Kolkata", "state": "West Bengal", "lat": 22.5726, "lon": 88.3639},
    {"name": "Siliguri", "state": "West Bengal", "lat": 26.7271, "lon": 88.3953},
    {"name": "Bhubaneswar", "state": "Odisha", "lat": 20.2961, "lon": 85.8245},
    {"name": "Guwahati", "state": "Assam", "lat": 26.1445, "lon": 91.7362},
    {"name": "Bhopal", "state": "Madhya Pradesh", "lat": 23.2599, "lon": 77.4126},
    {"name": "Indore", "state": "Madhya Pradesh", "lat": 22.7196, "lon": 75.8577},
    {"name": "Raipur", "state": "Chhattisgarh", "lat": 21.2514, "lon": 81.6296},
    {"name": "Hyderabad", "state": "Telangana", "lat": 17.3850, "lon": 78.4867},
    {"name": "Vijayawada", "state": "Andhra Pradesh", "lat": 16.5062, "lon": 80.6480},
    {"name": "Bengaluru", "state": "Karnataka", "lat": 12.9716, "lon": 77.5946},
    {"name": "Mysuru", "state": "Karnataka", "lat": 12.2958, "lon": 76.6394},
    {"name": "Chennai", "state": "Tamil Nadu", "lat": 13.0827, "lon": 80.2707},
    {"name": "Coimbatore", "state": "Tamil Nadu", "lat": 11.0168, "lon": 76.9558},
    {"name": "Kochi", "state": "Kerala", "lat": 9.9312, "lon": 76.2673},
    {"name": "Thiruvananthapuram", "state": "Kerala", "lat": 8.5241, "lon": 76.9366},
]


def selected_map_object(map_state):
    if not map_state:
        return None

    selection = map_state.get("selection", {})
    objects = selection.get("objects", {})

    for layer_objects in objects.values():
        if layer_objects:
            return layer_objects[0]

    return None


def show_india_location_map():
    st.sidebar.subheader(t("Select location on India map"))
    st.sidebar.caption(t("Click the nearest city or farming region marker."))

    locations_df = pd.DataFrame(INDIA_MAP_LOCATIONS)
    locations_df["label"] = locations_df["name"] + ", " + locations_df["state"]

    layer = pdk.Layer(
        "ScatterplotLayer",
        locations_df,
        id="india-locations",
        get_position="[lon, lat]",
        get_radius=45000,
        get_fill_color=[36, 130, 75, 190],
        get_line_color=[255, 255, 255],
        line_width_min_pixels=1,
        pickable=True,
        auto_highlight=True,
    )

    deck = pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        initial_view_state=pdk.ViewState(
            latitude=22.5,
            longitude=79.0,
            zoom=3.7,
            pitch=0,
        ),
        layers=[layer],
        tooltip={"text": "{label}"},
    )

    map_state = st.sidebar.pydeck_chart(
        deck,
        height=420,
        on_select="rerun",
        selection_mode="single-object",
        key="india_location_map",
    )
    selected_location = selected_map_object(map_state)

    if selected_location:
        st.session_state.farm_location = f"{selected_location['lat']},{selected_location['lon']}"
        st.sidebar.success(t(f"Selected {selected_location['name']}, {selected_location['state']}"))


st.title(t("🌾 Crop Shelf Life Prediction System"))
st.write(t("Predict crop shelf life from the farmer's location, harvest time, and weather conditions."))

if not API_KEY:
    st.warning(t("Weather API key not found. Add weather_api in Streamlit Cloud secrets."))

if selected_language != "English" and not GEMINI_API_KEY:
    st.warning(t("Gemini API key not found. Add gemini_api in Streamlit Cloud secrets to enable regional languages."))

show_india_location_map()


def weather_get(endpoint, params):
    if not API_KEY:
        return None

    try:
        response = requests.get(
            f"{WEATHER_BASE_URL}/{endpoint}",
            params={"key": API_KEY, **params},
            timeout=20,
        )
    except requests.RequestException as exc:
        st.error(t(f"Could not connect to WeatherAPI: {exc}"))
        return None

    if response.status_code != 200:
        st.error(t("Failed to fetch weather data."))
        try:
            st.json(response.json())
        except ValueError:
            st.write(response.text)
        return None

    return response.json()


def extract_hourly_weather(day_data):
    hourly = []

    for hour in day_data.get("hour", []):
        temp = hour.get("temp_c")
        humidity = hour.get("humidity")
        timestamp = hour.get("time")

        if temp is None or humidity is None or not timestamp:
            continue

        hourly.append(
            {
                "timestamp": datetime.strptime(timestamp, "%Y-%m-%d %H:%M"),
                "temp_c": float(temp),
                "humidity": float(humidity),
            }
        )

    return hourly


@st.cache_data(ttl=900)
def fetch_weather_timeline(location, harvest_dt, forecast_days):
    today = datetime.now().date()
    end_dt = datetime.combine(today + timedelta(days=forecast_days), time(23, 59))
    weather_rows = []

    day = harvest_dt.date()
    while day < today:
        data = weather_get("history.json", {"q": location, "dt": day.isoformat()})
        if data is None:
            return []

        for forecast_day in data.get("forecast", {}).get("forecastday", []):
            weather_rows.extend(extract_hourly_weather(forecast_day))

        day += timedelta(days=1)

    forecast_span = max((end_dt.date() - today).days + 1, 1)
    data = weather_get(
        "forecast.json",
        {
            "q": location,
            "days": forecast_span,
            "aqi": "no",
            "alerts": "no",
        },
    )
    if data is None:
        return []

    for forecast_day in data.get("forecast", {}).get("forecastday", []):
        weather_rows.extend(extract_hourly_weather(forecast_day))

    weather_rows.sort(key=lambda row: row["timestamp"])
    return [
        row
        for row in weather_rows
        if harvest_dt <= row["timestamp"] <= end_dt
    ]


def split_weather(rows):
    temp_seq = [row["temp_c"] for row in rows]
    humidity_seq = [row["humidity"] for row in rows]
    return temp_seq, humidity_seq


def risk_label(hours_remaining):
    if hours_remaining > 72:
        return "Safe Condition", "success"
    if hours_remaining > 24:
        return "Moderate Risk", "warning"
    return "High Risk - Spoilage Soon", "error"


available_crops = sorted(species_k_data.keys())
crop_display_names = {
    crop: t(crop.replace("_", " ").title())
    for crop in available_crops
}

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        species = st.selectbox(
            t("Crop"),
            available_crops,
            index=available_crops.index("potato"),
            format_func=lambda crop: crop_display_names[crop],
        )
        location = st.text_input(t("Farm location"), key="farm_location")

    with col2:
        harvest_date = st.date_input(t("Harvest date"), datetime.now().date())
        harvest_time = st.time_input(t("Harvest time"), datetime.now().time().replace(second=0, microsecond=0))

    forecast_days = st.slider(
        t("Future weather window"),
        min_value=1,
        max_value=10,
        value=5,
        help=t("The app uses forecast weather to estimate when the crop may spoil."),
    )

    submitted = st.form_submit_button(t("Predict Shelf Life"))


if submitted:
    harvest_dt = datetime.combine(harvest_date, harvest_time)
    now = datetime.now()

    if harvest_dt > now + timedelta(days=forecast_days):
        st.error(t("Harvest time is outside the selected future weather window."))
        st.stop()

    with st.spinner(t("Fetching weather for the harvest timeline...")):
        weather_rows = fetch_weather_timeline(location.strip(), harvest_dt, forecast_days)

    if len(weather_rows) < 5:
        st.error(t("Not enough hourly weather data returned for this location and harvest time."))
        st.stop()

    observed_rows = [row for row in weather_rows if row["timestamp"] <= now]
    future_rows = [row for row in weather_rows if row["timestamp"] > now]

    prediction_rows = weather_rows[:120]
    temp_seq, humidity_seq = split_weather(prediction_rows)

    try:
        remaining_hours = predict_rul(species, temp_seq, humidity_seq)
    except KeyError:
        st.error(t("This crop is not supported by the model yet."))
        st.stop()
    except Exception as exc:
        st.error(t(f"Prediction failed: {exc}"))
        st.stop()

    sequence_end = prediction_rows[-1]["timestamp"]
    spoilage_dt = sequence_end + timedelta(hours=remaining_hours)
    hours_from_now = (spoilage_dt - now).total_seconds() / 3600
    label, level = risk_label(hours_from_now)

    st.subheader(t("Prediction"))

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric(t("Weather hours used"), len(prediction_rows))
    metric_col2.metric(t("Remaining from now"), t(f"{max(hours_from_now, 0):.1f} hours"))
    metric_col3.metric(t("Estimated rot time"), spoilage_dt.strftime("%d %b %Y, %I:%M %p"))

    if level == "success":
        st.success(t(label))
    elif level == "warning":
        st.warning(t(label))
    else:
        st.error(t(label))

    st.caption(
        t(
            f"Using {len(observed_rows)} observed/current hours and {len(future_rows)} forecast hours "
            f"from {harvest_dt.strftime('%d %b %Y, %I:%M %p')} onward."
        )
    )

    chart_df = pd.DataFrame(weather_rows)
    chart_df = chart_df.set_index("timestamp")

    st.subheader(t("Weather Used"))
    chart_labels = {
        "temp_c": t("Temperature"),
        "humidity": t("Humidity"),
    }
    st.line_chart(chart_df[["temp_c", "humidity"]].rename(columns=chart_labels))

    with st.expander(t("Weather sample")):
        st.dataframe(
            chart_df.head(24).rename(
                columns={
                    "temp_c": t("Temperature C"),
                    "humidity": t("Humidity"),
                }
            ),
            use_container_width=True,
        )
