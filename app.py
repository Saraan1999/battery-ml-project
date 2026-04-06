import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import os
import plotly.express as px

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="BMS Analytics", layout="wide")

# ==============================
# STYLE
# ==============================
st.markdown("""
<style>
.stApp{
background:linear-gradient(120deg,#1f4037,#99f2c8);
}

.metric-box{
padding:20px;
border-radius:10px;
background:rgba(255,255,255,0.2);
text-align:center;
font-size:22px;
color:white;
}

.good{background:#2ecc71;padding:20px;border-radius:10px;color:white;font-size:25px;text-align:center;}
.moderate{background:#f39c12;padding:20px;border-radius:10px;color:white;font-size:25px;text-align:center;}
.critical{background:#e74c3c;padding:20px;border-radius:10px;color:white;font-size:25px;text-align:center;}

</style>
""", unsafe_allow_html=True)

st.title("🔋 Battery Management System Dashboard")

# ==============================
# BLYNK CONFIG
# ==============================
TOKEN="BK30-5V0EsYUhE8ipNp7CK008PgI92ru"

V0=f"https://blynk.cloud/external/api/get?token={TOKEN}&V0"
V1=f"https://blynk.cloud/external/api/get?token={TOKEN}&V1"
V3=f"https://blynk.cloud/external/api/get?token={TOKEN}&V3"

# ==============================
# LOAD MODELS
# ==============================
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")
clf = joblib.load("condition_classifier.pkl")
reg = joblib.load("life_regressor.pkl")

# ==============================
# HISTORY FILE
# ==============================
file="history.csv"

if not os.path.exists(file):
    pd.DataFrame(columns=[
        "battery_voltage_V",
        "current_mA",
        "charge_voltage_V",
        "Condition",
        "RUL_years"
    ]).to_csv(file,index=False)

# ==============================
# FETCH SENSOR FUNCTION
# ==============================
def fetch_value(url):
    try:
        r=requests.get(url)
        return float(r.text)
    except:
        return None

# ==============================
# FETCH + PREDICT BUTTON
# ==============================
if st.button("📡 Fetch Real-Time Data & Predict"):

    voltage=fetch_value(V0)
    current=fetch_value(V1)
    charge=fetch_value(V3)

    if None in [voltage,current,charge]:
        st.error("Sensor data fetch failed")
        st.stop()

    # Prediction
    data = pd.DataFrame([[voltage, current, charge]],
                    columns=['battery_voltage_V', 'current_mA', 'charge_voltage_V'])

    scaled = scaler.transform(data)

    cond=clf.predict(scaled)
    condition=le.inverse_transform(cond)[0]

    rul=reg.predict(scaled)[0]

    # Store session values
    st.session_state.voltage=voltage
    st.session_state.current=current
    st.session_state.charge=charge
    st.session_state.condition=condition
    st.session_state.rul=rul

    # Save history
    new=pd.DataFrame([[voltage,current,charge,condition,rul]],
    columns=["Voltage","Current","ChargeVoltage","Condition","RUL"])
    new.to_csv(file,mode="a",header=False,index=False)

# ==============================
# SENSOR DISPLAY GRID
# ==============================
col1,col2,col3=st.columns(3)

with col1:
    v=st.session_state.get("voltage",0)
    st.markdown(f'<div class="metric-box">🔋 Voltage<br>{v} V</div>',unsafe_allow_html=True)

with col2:
    c=st.session_state.get("current",0)
    st.markdown(f'<div class="metric-box">⚡ Current<br>{c} mA</div>',unsafe_allow_html=True)

with col3:
    ch=st.session_state.get("charge",0)
    st.markdown(f'<div class="metric-box">🔌 Charge Voltage<br>{ch} V</div>',unsafe_allow_html=True)

# ==============================
# RESULT DISPLAY
# ==============================
if "condition" in st.session_state:

    cond=st.session_state.condition
    rul=st.session_state.rul

    if cond=="Good":
        st.markdown(f'<div class="good">✅ Condition: {cond}<br>RUL: {rul:.2f} months</div>',unsafe_allow_html=True)

    elif cond=="Moderate":
        st.markdown(f'<div class="moderate">⚠ Condition: {cond}<br>RUL: {rul:.2f} months</div>',unsafe_allow_html=True)

    else:
        st.markdown(f'<div class="critical">❌ Condition: {cond}<br>RUL: {rul:.2f} months</div>',unsafe_allow_html=True)

# ==============================
# HISTORY TABLE
# ==============================
st.subheader("📊 Prediction History")

df=pd.read_csv(file)

st.dataframe(df,use_container_width=True)

# ==============================
# DOWNLOAD BUTTON
# ==============================
st.download_button(
"⬇ Download History CSV",
df.to_csv(index=False),
"bms_history.csv"
)

# ==============================
# EDA CHARTS
# ==============================
st.subheader("📈 Data Analysis")

fig=px.scatter(df,x="Voltage",y="RUL",color="Condition",
title="Voltage vs RUL")
st.plotly_chart(fig,use_container_width=True)

fig=px.scatter(df,x="Current",y="RUL",color="Condition",
title="Current vs RUL")
st.plotly_chart(fig,use_container_width=True)

fig=px.histogram(df,x="Voltage",color="Condition")
st.plotly_chart(fig,use_container_width=True)