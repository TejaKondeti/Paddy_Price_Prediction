import streamlit as st
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import plotly.express as px

# === CONFIG ===
WEATHERSTACK_API_KEY = "991d41de680a885c73baccb5e8dde742"

st.set_page_config(
    page_title="🌾 Paddy Price Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🌾"
)

# === CSS ===
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;700&display=swap');

:root {
    --primary: #4a90e2;
    --secondary: #50e3c2;
    --background-light: #f5f7fa;
    --background-white: #ffffff;
    --card-bg: #ffffff;
    --card-hover-bg: #e6f0ff;
    --shadow: 0 4px 12px rgba(74, 144, 226, 0.15);
    --text-color: #333333;
    --button-bg: #4a90e2;
    --button-hover-bg: #3a78cc;
    --input-border: #4a90e2;
}

body, .stApp {
    background: var(--background-light);
    color: var(--text-color);
    font-family: 'Montserrat', sans-serif;
    transition: background 0.3s ease, color 0.3s ease;
}

h1.big-title {
    color: var(--primary);
    font-weight: 900;
    text-align: center;
    font-size: 3.8rem;
    letter-spacing: 3px;
    margin-bottom: 0.25rem;
}

h2.subhead {
    color: var(--secondary);
    margin-bottom: 1.25rem;
    font-weight: 700;
    border-bottom: 3px solid var(--primary);
    padding-bottom: 0.3rem;
}

.card {
    background: var(--card-bg);
    padding: 2rem;
    border-radius: 16px;
    box-shadow: var(--shadow);
    transition: background 0.3s ease, box-shadow 0.3s ease;
    margin-bottom: 2rem;
}
.card:hover {
    background: var(--card-hover-bg);
    box-shadow: 0 8px 24px rgba(74, 144, 226, 0.3);
}

.metric-box {
    background: var(--button-bg);
    padding: 2rem 1.5rem;
    border-radius: 16px;
    text-align: center;
    box-shadow: 0 8px 20px rgba(74, 144, 226, 0.3);
    color: white;
    cursor: help;
    position: relative;
    transition: transform 0.2s ease;
}
.metric-box:hover {
    transform: scale(1.05);
}
.metric-box h3 {
    font-size: 1.3rem;
    font-weight: 700;
    margin-bottom: 0.6rem;
    color: var(--secondary);
}
.metric-box h2 {
    font-size: 3rem;
    font-weight: 900;
    letter-spacing: 1px;
}

.footer {
    text-align: center;
    color: #6b7280;
    font-size: 0.9rem;
    margin-top: 4rem;
    margin-bottom: 1.2rem;
    font-style: italic;
}
</style>
""", unsafe_allow_html=True)

# === FUNCTIONS ===
@st.cache_data
def load_data():
    return pd.read_csv("D:/HTML PRATICE/Streamlit/pricedetails.csv")

def get_weather_data(city_name):
    url = "http://api.weatherstack.com/current"
    params = {
        "access_key": WEATHERSTACK_API_KEY,
        "query": city_name,
        "units": "m"
    }
    try:
        response = requests.get(url, params=params, timeout=8)
        data = response.json()
        if "error" in data:
            return None, data["error"]["info"]
        return data, None
    except Exception as e:
        return None, str(e)

def generate_agri_suggestions(desc, temp_c, precip_mm):
    desc = desc.lower()
    suggestions = []
    if "rain" in desc or "drizzle" in desc or precip_mm > 0:    
        suggestions.append("⚠️ Avoid pesticide/fertilizer spraying due to rainfall.")
        suggestions.append("🚜 Check field drainage to prevent waterlogging.")
    else:
        suggestions.append("✅ Good weather for pesticide and fertilizer application.")
    if temp_c > 35:
        suggestions.append("🌞 Use mulching to conserve soil moisture.")
    elif temp_c < 10:
        suggestions.append("❄️ Protect young plants from cold stress.")
    else:
        suggestions.append("🌱 Conditions suitable for normal crop growth.")
    return suggestions

# === LOAD DATA ===
data = load_data()

# Lag-based model for Today's Prediction
data['Min_price_Lag1'] = data['Min_Price'].shift(1)
data['Max_price_Lag1'] = data['Max_Price'].shift(1)
data.dropna(inplace=True)

features = ['Min_price_Lag1', 'Max_price_Lag1']
if 'Temperature' in data.columns and 'Rainfall' in data.columns:
    features += ['Temperature', 'Rainfall']

X = data[features]
y_min = data['Min_Price']
y_max = data['Max_Price']

X_train, _, y_train_min, _ = train_test_split(X, y_min, test_size=0.2, random_state=42)
X_train2, _, y_train_max, _ = train_test_split(X, y_max, test_size=0.2, random_state=42)

min_model = RandomForestRegressor(n_estimators=100, random_state=42)
max_model = RandomForestRegressor(n_estimators=100, random_state=42)
min_model.fit(X_train, y_train_min)
max_model.fit(X_train2, y_train_max)

latest = data.iloc[-1]
latest_input = { 'Min_price_Lag1': latest['Min_price_Lag1'], 'Max_price_Lag1': latest['Max_price_Lag1'] }
if 'Temperature' in data.columns: latest_input['Temperature'] = latest['Temperature']
if 'Rainfall' in data.columns: latest_input['Rainfall'] = latest['Rainfall']

input_df = pd.DataFrame([latest_input])
default_pred_min = min_model.predict(input_df)[0]
default_pred_max = max_model.predict(input_df)[0]

# Simple model for Upload & Predict (only Min & Max)
X_simple = data[['Min_Price', 'Max_Price']]
y_simple_min = data['Min_Price']
y_simple_max = data['Max_Price']

simple_min_model = RandomForestRegressor(n_estimators=100, random_state=42)
simple_max_model = RandomForestRegressor(n_estimators=100, random_state=42)
simple_min_model.fit(X_simple, y_simple_min)
simple_max_model.fit(X_simple, y_simple_max)

# === SIDEBAR ===
st.sidebar.title("🔗 Navigation")
pages = {
    "📈 Price Trends": "price_trends",
    "📌 Today's Prediction": "todays_prediction",
    "🌤️ Weather & Suggestions": "weather_suggestions",
    "🧠 Marketing Insights": "Marketing_insights",
    "📤 Upload & Predict": "upload_predict",
    "📥 Download": "download"
}
page = st.sidebar.radio("", list(pages.keys()))

# === HEADER ===
st.markdown("<h1 class='big-title'>🌾 AI-Powered Paddy Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:1.3rem; color:#cbd5e1;'>Forecast min & max paddy prices using AI combined with weather data.</p>", unsafe_allow_html=True)
st.markdown("---")

# === PAGES ===
if pages[page] == "price_trends":
    st.markdown("<h2 class='subhead'>Historical Price Trends</h2>", unsafe_allow_html=True)
    fig = px.line(data, y=['Min_Price', 'Max_Price'], title="Min & Max Paddy Prices Over Time", labels={"value": "₹ per quintal"})
    st.plotly_chart(fig, use_container_width=True)

elif pages[page] == "upload_predict":
    st.markdown("<h2 class='subhead'>Upload CSV & Get Real-time Predictions</h2>", unsafe_allow_html=True)
    st.markdown("""
    Upload a CSV file with columns:
    **State, District, Market, Commodity, Variety, Grade, Arrival_Date, Min_Price, Max_Price, Modal_Price, Commodity_Code**

    Predictions will be made **only using Min_Price and Max_Price** columns.
    """)

    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded_file:
        try:
            df_upload = pd.read_csv(uploaded_file)
            required_cols = ['Min_Price', 'Max_Price']
            missing_cols = [col for col in required_cols if col not in df_upload.columns]

            if missing_cols:
                st.error(f"Missing columns: {missing_cols}")
            else:
                # Train a SIMPLE model just for upload predictions
                X_simple = data[['Min_Price', 'Max_Price']]
                y_simple_min = data['Min_Price']
                y_simple_max = data['Max_Price']

                simple_min_model = RandomForestRegressor(n_estimators=100, random_state=42)
                simple_max_model = RandomForestRegressor(n_estimators=100, random_state=42)
                simple_min_model.fit(X_simple, y_simple_min)
                simple_max_model.fit(X_simple, y_simple_max)

                # Predict on uploaded file (only Min_Price + Max_Price)
                X_upload = df_upload[['Min_Price', 'Max_Price']]
                df_upload['Predicted_Min_Price'] = simple_min_model.predict(X_upload)
                df_upload['Predicted_Max_Price'] = simple_max_model.predict(X_upload)

                st.success("✅ Predictions generated successfully!")
                st.dataframe(df_upload.head(20).style.format({
                    'Min_Price': '₹ {:.2f}',
                    'Max_Price': '₹ {:.2f}',
                    'Predicted_Min_Price': '₹ {:.2f}',
                    'Predicted_Max_Price': '₹ {:.2f}'
                }))

        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("📂 Upload a CSV file above to get predictions on your data.")


elif pages[page] == "todays_prediction":
    st.markdown("<h2 class='subhead'>Today's Price Forecast</h2>", unsafe_allow_html=True)
    pred_min = default_pred_min
    pred_max = default_pred_max

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-box">
            <h3>📉 Min Price</h3>
            <h2>₹ {pred_min:.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-box">
            <h3>📈 Max Price</h3>
            <h2>₹ {pred_max:.2f}</h2>
        </div>
        """, unsafe_allow_html=True)

elif pages[page] == "weather_suggestions":
    st.markdown("<h2 class='subhead'>Weather Details & Agricultural Suggestions</h2>", unsafe_allow_html=True)
    city_input = st.text_input("Enter city name:", value="Hyderabad", max_chars=50)
    if city_input:
        weather_data, error_msg = get_weather_data(city_input.strip())
        if weather_data:
            current = weather_data['current']
            st.markdown(f"### Current Weather in {city_input.title()}")
            st.markdown(f"🌡 Temperature: **{current['temperature']} °C**")
            st.markdown(f"☔ Precipitation: **{current.get('precip', 0)} mm**")
            st.markdown(f"💨 Wind Speed: **{current.get('wind_speed', 0)} km/h**")
            st.markdown(f"**Description:** _{current['weather_descriptions'][0]}_")

            suggestions = generate_agri_suggestions(current['weather_descriptions'][0], current['temperature'], current.get('precip', 0))
            st.markdown("### 🌿 Agricultural Suggestions")
            for sug in suggestions:
                st.markdown(f"- {sug}")
        else:
            st.error(f"❌ Weather data could not be fetched: {error_msg}")

elif pages[page] == "Marketing_insights":
    st.markdown("<h2 class='subhead'>Marketing & Agri Insights</h2>", unsafe_allow_html=True)
    st.markdown("""
    - 📊 Monitor demand to price competitively
    - 🤝 Build direct buyer relationships
    - 📈 Use weather forecasts for scheduling
    - 🌱 Promote sustainable practices
    - 📲 Use digital platforms for wider reach
    - 💬 Share farmer stories to build trust
    """)

elif pages[page] == "download":
    st.markdown("<h2 class='subhead'>Download Dataset</h2>", unsafe_allow_html=True)
    csv_data = data.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download Original Dataset (CSV)",
        data=csv_data,
        file_name="paddy_price_dataset.csv",
        mime="text/csv"
    )

# === FOOTER ===
st.markdown("<div class='footer'>© 2025 Paddy Price Predictor | Built with Streamlit & AI</div>", unsafe_allow_html=True)