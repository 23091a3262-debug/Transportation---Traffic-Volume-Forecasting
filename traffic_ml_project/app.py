import streamlit as st
import pandas as pd
import joblib
import datetime
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import hashlib
from docx import Document
import io

# Load historical data for insights
DATA_PATH = "data/Metro_Interstate_Traffic_Volume.csv"
df = pd.read_csv(DATA_PATH)
df['date_time'] = pd.to_datetime(df['date_time'], format='%d-%m-%Y %H:%M')
df['hour'] = df['date_time'].dt.hour
df['day_of_week'] = df['date_time'].dt.day_name()
df['month'] = df['date_time'].dt.month

# Page config and theme
st.set_page_config(page_title="Traffic Prediction", layout="wide", initial_sidebar_state="expanded")

# Inject custom CSS for a pastel color theme
st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(135deg, #ffe6e6 0%, #e6f7ff 50%, #f0f9ff 100%);
                color: #2c3e50;
            }
            .reportview-container .main .block-container{ background: rgba(255,255,255,0.8); border-radius:12px; padding:1rem 1.25rem; }
            .stButton>button, .stDownloadButton>button {
                background: linear-gradient(90deg, #ffb3ba, #ffdfba);
                color: #2c3e50;
                border: none;
                border-radius: 8px;
                padding: 8px 12px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            }
            h1, h2, h3, .css-1v0mbdj h1 { color: #2c3e50; }
            .st-expander { background: rgba(255,255,255,0.5); border-radius:8px; }
            .stAlert, .st-error, .st-success { color: inherit; }
            .footer { text-align: center; color: #666; font-size: 12px; margin-top: 50px; }
        </style>
        """,
        unsafe_allow_html=True,
)

# Use light plotly templates for charts
px.defaults.template = "plotly_white"

# ---------- LOAD MODEL & ENCODERS ----------
MODEL_PATH = "model/traffic_model.pkl"
HOLIDAY_ENC = "model/holiday_encoder.pkl"
WEATHER_ENC = "model/weather_encoder.pkl"
DESC_ENC = "model/description_encoder.pkl"
DAY_ENC = "model/day_encoder.pkl"

# Users file (simple persistent store)
USERS_FILE = os.path.join(os.path.dirname(__file__), "users.json")

model = joblib.load(MODEL_PATH)
holiday_encoder = joblib.load(HOLIDAY_ENC)
weather_encoder = joblib.load(WEATHER_ENC)
desc_encoder = joblib.load(DESC_ENC)
day_encoder = joblib.load(DAY_ENC)

# ---------- LOGIN PAGE ----------
def login_page():
    st.title("🚦 Traffic Prediction Dashboard")

    if "users" not in st.session_state:
        st.session_state["users"] = load_users()

    login_tab, register_tab = st.tabs(["Login", "Register"])

    with login_tab:
        st.subheader("Login to Continue")
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        if st.button("Login"):
            users = st.session_state.get("users", {})
            if username in users and users[username] == hash_password(password):
                st.session_state["login"] = username
                st.success("✅ Logged in")
                return
            else:
                st.error("❌ Invalid username or password")

    with register_tab:
        st.subheader("Create an Account")
        new_user = st.text_input("Choose a username", key="reg_user")
        new_pass = st.text_input("Choose a password", type="password", key="reg_pass")
        new_pass2 = st.text_input("Confirm password", type="password", key="reg_pass2")
        if st.button("Register"):
            if not new_user or not new_pass:
                st.error("Username and password cannot be empty")
            elif new_pass != new_pass2:
                st.error("Passwords do not match")
            else:
                users = st.session_state.get("users", {})
                if new_user in users:
                    st.error("Username already exists")
                else:
                    users[new_user] = hash_password(new_pass)
                    st.session_state["users"] = users
                    save_users(users)
                    # Prefill login username and notify user (avoid experimental_rerun)
                    st.session_state["login_username"] = new_user
                    st.success("Account created — please switch to the Login tab and sign in")

def load_users():
    try:
        if os.path.exists(USERS_FILE):
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def save_users(users: dict):
    try:
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(users, f)
    except Exception:
        pass

def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode("utf-8")).hexdigest()

# ---------- PREDICTION PAGE ----------
def prediction_dashboard():
    st.title("🚗 Traffic Prediction Dashboard")

    if 'prediction' not in st.session_state:
        st.session_state['prediction'] = None

    tab1, tab2 = st.tabs(["🚦 Traffic Prediction", "📊 Historical Insights"])

    with tab1:
        # Sidebar for inputs
        with st.sidebar:
            st.header("📝 Input Parameters")
            st.markdown("Select the date and time for traffic prediction.")
            selected_date = st.date_input("Select Date", datetime.date.today(), help="Choose the date for prediction")
            hour = st.slider("Select Hour (0-23)", 0, 23, 12, help="Select the hour of the day")
            day_name = selected_date.strftime("%A")

            st.markdown("---")
            st.subheader("Advanced Options")
            with st.expander("Weather & Holiday Settings"):
                holiday = st.selectbox("Holiday", options=list(holiday_encoder.classes_), index=0, help="Select if it's a holiday")
                weather_main = st.selectbox("Weather Main", options=list(weather_encoder.classes_), index=0, help="Main weather condition")
                weather_desc = st.selectbox("Weather Description", options=list(desc_encoder.classes_), index=0, help="Detailed weather description")

        # Build input using the values (use defaults if advanced not expanded)
        default_holiday = holiday_encoder.classes_[0] if len(holiday_encoder.classes_)>0 else ""
        default_weather = weather_encoder.classes_[0] if len(weather_encoder.classes_)>0 else ""
        default_desc = desc_encoder.classes_[0] if len(desc_encoder.classes_)>0 else ""

        input_df = pd.DataFrame({
            "hour": [int(hour)],
            "holiday": [holiday if 'holiday' in locals() else default_holiday],
            "weather_main": [weather_main if 'weather_main' in locals() else default_weather],
            "weather_description": [weather_desc if 'weather_desc' in locals() else default_desc],
            "day": [day_name]
        })

        # ---- Proper Encoding (FIXED) ----
        try:
            input_df["holiday"] = holiday_encoder.transform(input_df["holiday"].values)
            input_df["weather_main"] = weather_encoder.transform(input_df["weather_main"].values)
            input_df["weather_description"] = desc_encoder.transform(input_df["weather_description"].values)
            input_df["day"] = day_encoder.transform(input_df["day"].values)
        except Exception:
            st.error("⚠️ Selected value not found in encoder – retrain model")
            return

        # Reorder columns to match training features
        feature_order = ["hour", "holiday", "weather_main", "weather_description", "day"]
        try:
            X_pred = input_df[feature_order].astype(float)
        except Exception:
            st.error("⚠️ Failed to construct features for prediction")
            return

        # Main area
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("🔮 Prediction Results")
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("🔍 Predict Traffic", help="Click to get traffic prediction"):
                    pred = model.predict(X_pred)[0]
                    st.session_state['prediction'] = {
                        'pred': int(pred),
                        'traffic': "🟢 Low Traffic" if pred < 2000 else "🟡 Moderate Traffic" if pred < 4500 else "🔴 Heavy Traffic",
                        'date': selected_date,
                        'hour': hour,
                        'day': day_name,
                        'holiday': holiday if 'holiday' in locals() else default_holiday,
                        'weather_main': weather_main if 'weather_main' in locals() else default_weather,
                        'weather_desc': weather_desc if 'weather_desc' in locals() else default_desc
                    }
            with col_b:
                if st.button("🔄 Reset", help="Clear the current prediction"):
                    st.session_state['prediction'] = None
                    st.rerun()

            if st.session_state['prediction']:
                p = st.session_state['prediction']
                st.metric("🚘 Estimated Vehicles", f"{p['pred']:,}", help="Predicted number of vehicles")
                st.metric("🚦 Traffic Level", p['traffic'], help="Traffic intensity based on vehicle count")

                st.markdown("**📋 Prediction Details:**")
                st.write(f"**Date:** {p['date']} ({p['day']})")
                st.write(f"**Hour:** {p['hour']}:00")
                st.write(f"**Holiday:** {p['holiday']}")
                st.write(f"**Weather:** {p['weather_main']} - {p['weather_desc']}")

                # Create DOCX report
                doc = Document()
                doc.add_heading('Traffic Prediction Report', 0)
                doc.add_paragraph(f'Username: {st.session_state.get("login")}')
                doc.add_paragraph(f'Date: {p["date"]}')
                doc.add_paragraph(f'Hour: {p["hour"]}')
                doc.add_paragraph(f'Day: {p["day"]}')
                doc.add_paragraph(f'Holiday: {p["holiday"]}')
                doc.add_paragraph(f'Weather Main: {p["weather_main"]}')
                doc.add_paragraph(f'Weather Description: {p["weather_desc"]}')
                doc.add_paragraph(f'Estimated Vehicles: {p["pred"]}')
                doc.add_paragraph(f'Traffic Level: {p["traffic"]}')

                buffer = io.BytesIO()
                doc.save(buffer)
                buffer.seek(0)

                st.download_button(
                    label="⬇ Download Report (.docx)",
                    data=buffer,
                    file_name="traffic_prediction_report.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    help="Download a detailed report in Word format"
                )

        with col2:
            st.subheader("📈 Traffic Analysis")
            if st.session_state['prediction']:
                p = st.session_state['prediction']
                
                # Gauge for predicted traffic
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=p['pred'],
                    title={'text': "Predicted Traffic Volume (Vehicles)"},
                    gauge={
                        'axis': {'range': [0, 7000]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 2000], 'color': "lightgreen", 'name': "Low"},
                            {'range': [2000, 4500], 'color': "yellow", 'name': "Moderate"},
                            {'range': [4500, 7000], 'color': "red", 'name': "Heavy"}
                        ],
                        'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': p['pred']}
                    }
                ))
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge)
                
                # Line chart with prediction marker
                avg_hourly = df.groupby('hour')['traffic_volume'].mean().reset_index()
                fig_line = px.line(avg_hourly, x='hour', y='traffic_volume', 
                                   title="Average Traffic by Hour (with Your Prediction)",
                                   labels={'traffic_volume': 'Average Vehicles', 'hour': 'Hour of Day'})
                fig_line.add_scatter(x=[p['hour']], y=[p['pred']], mode='markers', 
                                     marker=dict(size=12, color='red', symbol='star'),
                                     name='Your Prediction')
                fig_line.update_layout(height=400)
                st.plotly_chart(fig_line)
                
                avg_for_hour = avg_hourly[avg_hourly['hour'] == p['hour']]['traffic_volume'].values[0]
                comparison = "below" if p['pred'] < avg_for_hour else "above"
                st.markdown(f"**💡 Insight:** Your prediction of {p['pred']:,} vehicles at {p['hour']}:00 is **{comparison}** the historical average ({int(avg_for_hour):,}) for this hour.")

    with tab2:
        st.header("📊 Historical Traffic Insights")
        st.markdown("Explore historical traffic patterns from the dataset.")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Average Traffic by Hour")
            avg_hourly = df.groupby('hour')['traffic_volume'].mean().reset_index()
            fig1 = px.bar(avg_hourly, x='hour', y='traffic_volume', title="Average Traffic Volume by Hour",
                          labels={'traffic_volume': 'Average Vehicles', 'hour': 'Hour'},
                          color='traffic_volume', color_continuous_scale='Blues')
            st.plotly_chart(fig1)

        with col2:
            st.subheader("Traffic by Day of Week")
            avg_daily = df.groupby('day_of_week')['traffic_volume'].mean().reset_index()
            # Order days
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            avg_daily['day_of_week'] = pd.Categorical(avg_daily['day_of_week'], categories=day_order, ordered=True)
            avg_daily = avg_daily.sort_values('day_of_week')
            fig2 = px.bar(avg_daily, x='day_of_week', y='traffic_volume', title="Average Traffic by Day of Week",
                          labels={'traffic_volume': 'Average Vehicles', 'day_of_week': 'Day'},
                          color='traffic_volume', color_continuous_scale='Greens')
            st.plotly_chart(fig2)

        st.subheader("Traffic Heatmap: Hour vs Day of Week")
        heatmap_data = df.pivot_table(values='traffic_volume', index='day_of_week', columns='hour', aggfunc='mean')
        heatmap_data = heatmap_data.reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
        fig3 = px.imshow(heatmap_data, 
                         title="Average Traffic Heatmap (Darker = Higher Traffic)",
                         labels=dict(x="Hour of Day", y="Day of Week", color="Avg Vehicles"),
                         color_continuous_scale='RdYlGn_r')
        fig3.update_layout(height=400)
        st.plotly_chart(fig3)

        st.subheader("Traffic Distribution")
        fig4 = px.histogram(df, x='traffic_volume', nbins=30, title="Distribution of Traffic Volume",
                            labels={'traffic_volume': 'Traffic Volume (Vehicles)'},
                            color_discrete_sequence=['lightblue'])
        fig4.add_vline(x=df['traffic_volume'].mean(), line_dash="dash", line_color="red", 
                       annotation_text="Average", annotation_position="top right")
        st.plotly_chart(fig4)

    # Footer
    st.markdown("---")
    st.markdown('<div class="footer">🚗 Traffic Prediction Dashboard | Data from Metro Interstate | Predictions are estimates and may vary.</div>', unsafe_allow_html=True)

# ---------- APP CONTROLLER ----------
if "login" not in st.session_state:
    st.session_state["login"] = False

# Always show the login page first; if login is set during the call,
# run the prediction dashboard immediately without requiring a rerun.
login_page()
if st.session_state.get("login"):
    prediction_dashboard()
