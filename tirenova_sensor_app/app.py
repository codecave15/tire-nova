"""
Main Streamlit application entry point for the Tirenova Sensor Monitoring App.
Handles the web interface, user interactions, and orchestrates data visualization.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os
import joblib
import time
from modules.data_handler import simulate_reading
from modules.risk_model import predict_batch_average
from streamlit_autorefresh import st_autorefresh

# Add auto-refresh when not in simulation mode
if "running" not in st.session_state or not st.session_state.running:
    st_autorefresh(interval=5000, key="datarefresh")

st.set_page_config(page_title="Tirenova Sensor Monitor", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {text-align: center; color: #1E88E5; margin-bottom: 0;}
    .sub-header {text-align: center; color: #424242; margin-top: 0;}
    .stMetric {background-color: #f0f2f6; padding: 15px; border-radius: 5px; box-shadow: 0 1px 3px rgba(0,0,0,0.12);}
    .metric-row {margin-bottom: 20px;}
    .status-indicator {font-size: 18px; font-weight: bold; margin-bottom: 10px;}
    .running {color: #4CAF50;}
    .idle {color: #9E9E9E;}
    .download-btn {background-color: #1E88E5; color: white; padding: 10px; border-radius: 5px;}
    .chart-container {background-color: white; padding: 10px; border-radius: 5px; box-shadow: 0 1px 3px rgba(0,0,0,0.12);}
    .alert-high {color: #F44336; font-weight: bold;}
    .alert-normal {color: #4CAF50; font-weight: bold;}
    .progress-label {font-size: 14px; margin-bottom: 5px;}
</style>
""", unsafe_allow_html=True)

# ----------------------
# Session State
# ----------------------
if "raw_data" not in st.session_state:
    st.session_state.raw_data = []  # every manual reading
if "batch_buffer" not in st.session_state:
    st.session_state.batch_buffer = []  # buffer of current batch (size N)
if "history" not in st.session_state:
    st.session_state.history = []  # list of batch summaries
if "form_inside_temp" not in st.session_state:
    st.session_state.form_inside_temp = 25.0
if "form_outside_temp" not in st.session_state:
    st.session_state.form_outside_temp = 20.0
if "form_pressure" not in st.session_state:
    st.session_state.form_pressure = 30.0
if "form_vibration" not in st.session_state:
    st.session_state.form_vibration = 0.0
if "form_speed" not in st.session_state:
    st.session_state.form_speed = 0.0  # Ensure it's a float
if "running" not in st.session_state:
    st.session_state.running = False  # Simulation running state
if "data" not in st.session_state:
    st.session_state.data = pd.DataFrame(columns=["time","inside_temp","outside_temp","pressure","vibration","speed"])  # DataFrame for continuous simulation

# ----------------------
# Sidebar Settings
# ----------------------
st.sidebar.title("⚙️ Settings")

# Add simulation status indicator to sidebar
status = "🟢 Running Simulation" if st.session_state.running else "⚪ Idle"
st.sidebar.markdown(f"<div class='status-indicator {'running' if st.session_state.running else 'idle'}'><strong>Status:</strong> {status}</div>", unsafe_allow_html=True)

BATCH_SIZE = st.sidebar.number_input("Readings per batch (represents 10 sec)", min_value=1, max_value=60, value=10, step=1)
st.sidebar.markdown("Each batch represents 10 seconds in your real setup. For now, we treat **1 submitted reading = 1 second**.")

st.sidebar.subheader("Alert Thresholds")
ALERT_LIMITS = {
    "inside_temp": st.sidebar.number_input("Max Inside Temperature (°C)", value=80.0, step=1.0),
    "outside_temp": st.sidebar.number_input("Max Outside Temperature (°C)", value=45.0, step=1.0),
    "pressure": st.sidebar.number_input("Max Pressure (psi)", value=40.0, step=1.0),
    "vibration": st.sidebar.number_input("Max Vibration (m/s²)", value=5.0, step=0.1),
    "speed": st.sidebar.number_input("Max Speed (km/h)", value=120.0, step=1.0),
}

st.sidebar.subheader("Stop Detection")
stop_minutes = st.sidebar.number_input("Stop window (minutes)", min_value=0.0, value=2.0, step=0.5)
STOP_CONSECUTIVE = st.sidebar.number_input("Stop readings in a row (speed == 0) to mark stop", min_value=1, max_value=600, value=int(stop_minutes*60) if stop_minutes > 0 else 1, step=1)
st.sidebar.caption("A stop is marked if speed == 0 for this many consecutive readings.")

colA, colB = st.sidebar.columns(2)
with colA:
    if st.button("🧹 Reset Data", help="Clear all raw and batch data."):
        st.session_state.raw_data.clear()
        st.session_state.batch_buffer.clear()
        st.session_state.history.clear()
with colB:
    if st.button("🧮 Clear Current Batch", help="Clear only the current (incomplete) batch buffer."):
        st.session_state.batch_buffer.clear()

# ----------------------
# Header
# ----------------------
st.markdown("<h1 class='main-header'>🚗 Tirenova Sensor Monitor</h1>", unsafe_allow_html=True)
st.markdown("<h3 class='sub-header'>Real-time Tire Monitoring & Risk Assessment</h3>", unsafe_allow_html=True)

# Add batch progress indicator
progress_pct = len(st.session_state.batch_buffer) / BATCH_SIZE
st.markdown("<p class='progress-label'>Batch Completion Progress:</p>", unsafe_allow_html=True)
st.progress(progress_pct, text=f"{len(st.session_state.batch_buffer)}/{BATCH_SIZE} readings")

# ----------------------
# Simulation Controls
# ----------------------
sim_col1, sim_col2 = st.columns(2)

with sim_col1:
    if st.button("▶️ Start Simulation", help="Begin generating random sensor readings continuously", disabled=st.session_state.running):
        st.session_state.running = True
        st.toast("Continuous simulation started!")
        
with sim_col2:
    if st.button("⏹ Stop Simulation", help="Stop the simulation loop", disabled=not st.session_state.running):
        st.session_state.running = False
        st.toast("Simulation stopped.")

# ----------------------
# Simulation & Input Form
# ----------------------
if st.button("🎲 Simulate Reading", help="Generate a realistic random reading and prefill the form"):
    sim = simulate_reading()
    st.session_state.form_inside_temp = sim["inside_temp"]
    st.session_state.form_outside_temp = sim["outside_temp"]
    st.session_state.form_pressure = sim["pressure"]
    st.session_state.form_vibration = sim["vibration"]
    st.session_state.form_speed = sim["speed"]
    st.toast("Simulated reading filled into the form.")

with st.form("sensor_form", clear_on_submit=True):
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        inside_temp = st.number_input("Inside Temperature (°C)", value=st.session_state.form_inside_temp, step=0.1, key="widget_inside_temp")
    with c2:
        outside_temp = st.number_input("Outside Temperature (°C)", value=st.session_state.form_outside_temp, step=0.1, key="widget_outside_temp")
    with c3:
        pressure = st.number_input("Pressure (psi)", value=st.session_state.form_pressure, step=0.1, key="widget_pressure")
    with c4:
        vibration = st.number_input("Vibration (m/s²)", value=st.session_state.form_vibration, step=0.1, key="widget_vibration")
    with c5:
        speed = st.number_input("Speed (km/h)", value=float(st.session_state.form_speed), step=0.1, key="widget_speed")

    submitted = st.form_submit_button("➕ Add Reading")

# Function to process a completed batch
def process_batch(timestamp=None):
    if timestamp is None:
        timestamp = datetime.now()
        
    df_batch = pd.DataFrame(st.session_state.batch_buffer)
    avg_vals = df_batch[["inside_temp", "outside_temp", "pressure", "vibration", "speed"]].mean()

    alerts = []
    for key, limit in ALERT_LIMITS.items():
        if avg_vals[key] > limit:
            alerts.append(f"{key.upper()} ALERT: Avg {avg_vals[key]:.2f} > Limit {limit:.2f}")

    # Risk prediction using trained model
    risk_pred = None
    risk_label = None
    overall_scenario = None
    risk_probability = 0.0
    
    try:
        # Individual risk prediction using trained model (existing functionality)
        model_path = os.path.join("models", "risk_predictor.pkl")
        model = joblib.load(model_path)
        # Calculate temperature difference for model input
        temp_diff = float(avg_vals["inside_temp"]) - float(avg_vals["outside_temp"])
        X = [[float(avg_vals["inside_temp"]), float(avg_vals["outside_temp"]), temp_diff, 
              float(avg_vals["pressure"]), float(avg_vals["vibration"]), float(avg_vals["speed"])]]
        pred_val = int(model.predict(X)[0])
        risk_pred = pred_val
        risk_label = "HIGH RISK ⚠️" if pred_val == 1 else "SAFE ✅"
        
        # Batch average scenario prediction (new functionality)
        result = predict_batch_average(df_batch)
        overall_scenario = result["predicted_label"]
        risk_probability = result["risk_probability"]
        
        # Display scenario result with appropriate status card
        if overall_scenario == "HIGH RISK":
            st.error(f"Batch Scenario: {overall_scenario} (Risk Probability: {risk_probability:.2f})")
        else:
            st.success(f"Batch Scenario: {overall_scenario}")
    except Exception as e:
        st.info(f"Risk model not found or failed to load. Train it via modules/model_trainer.py. Error: {str(e)}")

    batch_summary = {
        "timestamp": timestamp,
        "avg_inside_temp": float(avg_vals["inside_temp"]),
        "avg_outside_temp": float(avg_vals["outside_temp"]),
        "avg_pressure": float(avg_vals["pressure"]),
        "avg_vibration": float(avg_vals["vibration"]),
        "avg_speed": float(avg_vals["speed"]),
        "alerts": alerts,
        "risk": risk_pred,
        "risk_label": risk_label,
        "overall_scenario": overall_scenario,
        "risk_probability": risk_probability
    }
    st.session_state.history.append(batch_summary)
    st.session_state.batch_buffer.clear()

# ----------------------
# Continuous Simulation
# ----------------------
# Create a placeholder for live updates
placeholder = st.empty()

# Continuous simulation loop
if st.session_state.running:
    # This will run in a loop as long as running is True
    while st.session_state.running:
        # Generate a new reading
        sim = simulate_reading()
        now = datetime.now()
        reading = {"time": now, "inside_temp": sim["inside_temp"], "outside_temp": sim["outside_temp"], 
                  "pressure": sim["pressure"], "vibration": sim["vibration"], "speed": sim["speed"]}
        
        # Add to raw data and batch buffer
        st.session_state.raw_data.append(reading)
        st.session_state.batch_buffer.append(reading)
        
        # Update the session state data DataFrame
        new_row = pd.DataFrame([reading])
        st.session_state.data = pd.concat([st.session_state.data, new_row], ignore_index=True)
        
        # If batch is complete, process it
        if len(st.session_state.batch_buffer) >= BATCH_SIZE:
            process_batch(now)
            
        # Update the UI with the latest data
        with placeholder.container():
            # Create DataFrames from session state
            raw_df = pd.DataFrame(st.session_state.raw_data) if st.session_state.raw_data else pd.DataFrame(columns=["time","inside_temp","outside_temp","pressure","vibration","speed"])
            hist_df = pd.DataFrame(st.session_state.history) if st.session_state.history else pd.DataFrame(columns=["timestamp","avg_inside_temp","avg_outside_temp","avg_pressure","avg_vibration","avg_speed","alerts","risk","risk_label"])
            
            # Display metrics in a dashboard style
            st.markdown("<div class='metric-row'>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Readings", len(raw_df))
            m2.metric("Current Batch Size", len(st.session_state.batch_buffer))
            m3.metric("Batches Completed", len(hist_df))
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Calculate overall averages from batch history
            if not hist_df.empty:
                # Calculate overall averages across ALL batches
                overall_avg = hist_df.mean(numeric_only=True)
                
                # Display detailed metrics for each average in a card-based layout
                st.subheader("📊 Overall Batch Averages")
                st.markdown("<div class='metric-row'>", unsafe_allow_html=True)
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Inside Temp (°C)", f"{overall_avg['avg_inside_temp']:.2f}")
                c2.metric("Outside Temp (°C)", f"{overall_avg['avg_outside_temp']:.2f}")
                c3.metric("Pressure (psi)", f"{overall_avg['avg_pressure']:.2f}")
                c4.metric("Vibration (m/s²)", f"{overall_avg['avg_vibration']:.2f}")
                c5.metric("Speed (km/h)", f"{overall_avg['avg_speed']:.2f}")
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Calculate ONE single "Overall Value" by averaging all overall averages
                overall_value = overall_avg[["avg_inside_temp", "avg_outside_temp", "avg_pressure", "avg_vibration", "avg_speed"]].mean()
                
                # Display the overall value prominently
                st.metric("🌍 Overall Value", f"{overall_value:.2f}", help="Average of all sensor metrics across all batches")
                
                # Display the latest AI risk prediction with enhanced styling
                latest_scenario = hist_df.iloc[-1]["overall_scenario"]
                latest_probability = hist_df.iloc[-1]["risk_probability"]
                
                if latest_scenario == "HIGH RISK":
                    st.markdown(f"<div class='alert-high'>⚠️ AI Risk Scenario: {latest_scenario} (Risk Probability: {latest_probability:.2f})</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='alert-normal'>✅ AI Risk Scenario: {latest_scenario}</div>", unsafe_allow_html=True)
            else:
                st.info("Overall averages will appear once the first batch completes.")
            
            # Calculate stop periods
            stop_periods = []
            if not raw_df.empty and STOP_CONSECUTIVE > 0:
                # Sort by time just in case
                raw_df = raw_df.sort_values("time").reset_index(drop=True)
                consec = 0
                start_idx = None
                for i, row in raw_df.iterrows():
                    if row["speed"] == 0:
                        consec += 1
                        if consec == 1:
                            start_idx = i
                        if consec >= STOP_CONSECUTIVE:
                            # mark a stop period from first zero to current index
                            start_time = raw_df.loc[start_idx, "time"]
                            end_time = raw_df.loc[i, "time"]
                            # Avoid duplicating overlapping spans: store only when the run ends
                    else:
                        if consec >= STOP_CONSECUTIVE and start_idx is not None:
                            stop_periods.append((raw_df.loc[start_idx, "time"], raw_df.loc[i-1, "time"]))
                        consec = 0
                        start_idx = None
                # If ended while in a stop
                if consec >= STOP_CONSECUTIVE and start_idx is not None:
                    stop_periods.append((raw_df.loc[start_idx, "time"], raw_df.loc[len(raw_df)-1, "time"]))
            
            # Layout: Left = Live Readings & Batches, Right = Charts
            left, right = st.columns([1, 1.2])
            
            with left:
                st.subheader("📜 Live Readings (Raw)")
                st.dataframe(raw_df, use_container_width=True)
            
                st.subheader("📦 Batch Averages (10-sec windows)")
                if not hist_df.empty:
                    st.dataframe(hist_df, use_container_width=True)
                else:
                    st.info("No completed batches yet. Add readings to fill the first batch.")
                    
                # Downloads with enhanced styling
                if not raw_df.empty:
                    st.download_button(
                        "⬇️ Download Raw Readings (CSV)",
                        data=raw_df.to_csv(index=False).encode("utf-8"),
                        file_name="raw_readings.csv",
                        mime="text/csv",
                        # In the simulation loop, modify the key to include a more unique identifier
                        key=f"download_raw_readings_sim_{now.timestamp()}_{id(raw_df)}"
                    )
                if not hist_df.empty:
                    st.download_button(
                        "⬇️ Download Batch History (CSV)",
                        data=hist_df.to_csv(index=False).encode("utf-8"),
                        file_name="batch_history.csv",
                        mime="text/csv",
                        key=f"download_batch_history_sim_{now.timestamp()}_{id(hist_df)}"
                    )
            
            with right:
                st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                st.subheader("📈 Batch Averages Over Time")
                if not hist_df.empty:
                    fig1, ax1 = plt.subplots(figsize=(10, 6))
                    ax1.plot(hist_df["timestamp"], hist_df["avg_inside_temp"], label="Avg Inside Temp (°C)", linewidth=2)
                    ax1.plot(hist_df["timestamp"], hist_df["avg_outside_temp"], label="Avg Outside Temp (°C)", linewidth=2)
                    ax1.plot(hist_df["timestamp"], hist_df["avg_pressure"], label="Avg Pressure (psi)", linewidth=2)
                    ax1.plot(hist_df["timestamp"], hist_df["avg_vibration"], label="Avg Vibration (m/s²)", linewidth=2)
                    ax1.plot(hist_df["timestamp"], hist_df["avg_speed"], label="Avg Speed (km/h)", linewidth=2)
            
                    # Mark alert batches
                    for i, alerts in enumerate(hist_df["alerts"]):
                        if isinstance(alerts, list) and len(alerts) > 0:
                            ax1.axvline(hist_df["timestamp"].iloc[i], linestyle="--", alpha=0.6, color="red")
            
                    ax1.set_xlabel("Time")
                    ax1.set_ylabel("Avg Values")
                    ax1.legend()
                    ax1.grid(True, alpha=0.3)
                    plt.xticks(rotation=25)
                    st.pyplot(fig1)
                else:
                    st.info("Chart will appear once the first batch completes.")
                st.markdown("</div>", unsafe_allow_html=True)
            
                st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                st.subheader("🛑 Stop Periods on Raw Time Series")
                if not raw_df.empty:
                    fig2, ax2 = plt.subplots(figsize=(10, 6))
                    ax2.plot(raw_df["time"], raw_df["inside_temp"], label="Inside Temp (°C)", linewidth=2)
                    ax2.plot(raw_df["time"], raw_df["outside_temp"], label="Outside Temp (°C)", linewidth=2)
                    ax2.plot(raw_df["time"], raw_df["pressure"], label="Pressure (psi)", linewidth=2)
                    ax2.plot(raw_df["time"], raw_df["vibration"], label="Vibration (m/s²)", linewidth=2)
                    ax2.plot(raw_df["time"], raw_df["speed"], label="Speed (km/h)", linewidth=2)
                    # Shade stop periods
                    for start, end in stop_periods:
                        ax2.axvspan(start, end, alpha=0.2, color="red", label="Stop Period" if start == stop_periods[0][0] else "")
                    ax2.set_xlabel("Time")
                    ax2.set_ylabel("Raw Values")
                    ax2.legend()
                    ax2.grid(True, alpha=0.3)
                    plt.xticks(rotation=25)
                    st.pyplot(fig2)
                else:
                    st.info("Add readings to see the raw time series.")
                st.markdown("</div>", unsafe_allow_html=True)
        
        # Sleep for 1 second before the next reading
        time.sleep(1)

# ----------------------
# On Submit: store raw + feed batch buffer
# ----------------------
if submitted:
    now = datetime.now()
    reading = {"time": now, "inside_temp": inside_temp, "outside_temp": outside_temp, "pressure": pressure, "vibration": vibration, "speed": speed}
    st.session_state.raw_data.append(reading)
    st.session_state.batch_buffer.append(reading)

    # If batch is complete, process it
    if len(st.session_state.batch_buffer) >= BATCH_SIZE:
        process_batch(now)

# ----------------------
# Display UI when not running simulation
# ----------------------
if not st.session_state.running:
    # ----------------------
    # DataFrames
    # ----------------------
    raw_df = pd.DataFrame(st.session_state.raw_data) if st.session_state.raw_data else pd.DataFrame(columns=["time","inside_temp","outside_temp","pressure","vibration","speed"])
    hist_df = pd.DataFrame(st.session_state.history) if st.session_state.history else pd.DataFrame(columns=["timestamp","avg_inside_temp","avg_outside_temp","avg_pressure","avg_vibration","avg_speed","alerts","risk","risk_label"])
    
    # ----------------------
    # Metrics & Averages with enhanced styling
    # ----------------------
    st.markdown("<div class='metric-row'>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Readings", len(raw_df))
    m2.metric("Current Batch Size", len(st.session_state.batch_buffer))
    m3.metric("Batches Completed", len(hist_df))
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Calculate overall averages from batch history
    if not hist_df.empty:
        # Calculate overall averages across ALL batches
        overall_avg = hist_df.mean(numeric_only=True)
        
        # Display detailed metrics for each average in a card-based layout
        st.subheader("📊 Overall Batch Averages")
        st.markdown("<div class='metric-row'>", unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Inside Temp (°C)", f"{overall_avg['avg_inside_temp']:.2f}")
        c2.metric("Outside Temp (°C)", f"{overall_avg['avg_outside_temp']:.2f}")
        c3.metric("Pressure (psi)", f"{overall_avg['avg_pressure']:.2f}")
        c4.metric("Vibration (m/s²)", f"{overall_avg['avg_vibration']:.2f}")
        c5.metric("Speed (km/h)", f"{overall_avg['avg_speed']:.2f}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Calculate ONE single "Overall Value" by averaging all overall averages
        overall_value = overall_avg[["avg_inside_temp", "avg_outside_temp", "avg_pressure", "avg_vibration", "avg_speed"]].mean()
        
        # Display the overall value prominently
        st.metric("🌍 Overall Value", f"{overall_value:.2f}", help="Average of all sensor metrics across all batches")
        
        # Display the latest AI risk prediction with enhanced styling
        latest_scenario = hist_df.iloc[-1]["overall_scenario"]
        latest_probability = hist_df.iloc[-1]["risk_probability"]
        
        if latest_scenario == "HIGH RISK":
            st.markdown(f"<div class='alert-high'>⚠️ AI Risk Scenario: {latest_scenario} (Risk Probability: {latest_probability:.2f})</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='alert-normal'>✅ AI Risk Scenario: {latest_scenario}</div>", unsafe_allow_html=True)
    else:
        st.info("Overall averages will appear once the first batch completes.")
    
    # ----------------------
    # Stop Detection (from raw data)
    # ----------------------
    stop_periods = []
    if not raw_df.empty and STOP_CONSECUTIVE > 0:
        # Sort by time just in case
        raw_df = raw_df.sort_values("time").reset_index(drop=True)
        consec = 0
        start_idx = None
        for i, row in raw_df.iterrows():
            if row["speed"] == 0:
                consec += 1
                if consec == 1:
                    start_idx = i
                if consec >= STOP_CONSECUTIVE:
                    # mark a stop period from first zero to current index
                    start_time = raw_df.loc[start_idx, "time"]
                    end_time = raw_df.loc[i, "time"]
                    # Avoid duplicating overlapping spans: store only when the run ends
            else:
                if consec >= STOP_CONSECUTIVE and start_idx is not None:
                    stop_periods.append((raw_df.loc[start_idx, "time"], raw_df.loc[i-1, "time"]))
                consec = 0
                start_idx = None
        # If ended while in a stop
        if consec >= STOP_CONSECUTIVE and start_idx is not None:
            stop_periods.append((raw_df.loc[start_idx, "time"], raw_df.loc[len(raw_df)-1, "time"]))
    
    # ----------------------
    # Layout: Left = Live Readings & Batches, Right = Charts
    # ----------------------
    left, right = st.columns([1, 1.2])
    
    with left:
        st.subheader("📜 Live Readings (Raw)")
        st.dataframe(raw_df, use_container_width=True)
    
        st.subheader("📦 Batch Averages (10-sec windows)")
        if not hist_df.empty:
            st.dataframe(hist_df, use_container_width=True)
        else:
            st.info("No completed batches yet. Add readings to fill the first batch.")
    
        # Downloads with enhanced styling
        if not raw_df.empty:
            st.download_button(
                "⬇️ Download Raw Readings (CSV)",
                data=raw_df.to_csv(index=False).encode("utf-8"),
                file_name="raw_readings.csv",
                mime="text/csv",
                key=f"download_raw_readings_static_{id(raw_df)}"
            )
        if not hist_df.empty:
            st.download_button(
                "⬇️ Download Batch History (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="batch_history.csv",
                mime="text/csv",
                key=f"download_batch_history_static_{id(hist_df)}"
            )
    
    with right:
        st.subheader("📈 Batch Averages Over Time")
        if not hist_df.empty:
            fig1, ax1 = plt.subplots()
            ax1.plot(hist_df["timestamp"], hist_df["avg_inside_temp"], label="Avg Inside Temp (°C)")
            ax1.plot(hist_df["timestamp"], hist_df["avg_outside_temp"], label="Avg Outside Temp (°C)")
            ax1.plot(hist_df["timestamp"], hist_df["avg_pressure"], label="Avg Pressure (psi)")
            ax1.plot(hist_df["timestamp"], hist_df["avg_vibration"], label="Avg Vibration (m/s²)")
            ax1.plot(hist_df["timestamp"], hist_df["avg_speed"], label="Avg Speed (km/h)")
    
            # Mark alert batches
            for i, alerts in enumerate(hist_df["alerts"]):
                if isinstance(alerts, list) and len(alerts) > 0:
                    ax1.axvline(hist_df["timestamp"].iloc[i], linestyle="--", alpha=0.6)
    
            ax1.set_xlabel("Time")
            ax1.set_ylabel("Avg Values")
            ax1.legend()
            plt.xticks(rotation=25)
            st.pyplot(fig1)
        else:
            st.info("Chart will appear once the first batch completes.")
    
        st.subheader("🛑 Stop Periods on Raw Time Series")
        if not raw_df.empty:
            fig2, ax2 = plt.subplots()
            ax2.plot(raw_df["time"], raw_df["inside_temp"], label="Inside Temp (°C)")
            ax2.plot(raw_df["time"], raw_df["outside_temp"], label="Outside Temp (°C)")
            ax2.plot(raw_df["time"], raw_df["pressure"], label="Pressure (psi)")
            ax2.plot(raw_df["time"], raw_df["vibration"], label="Vibration (m/s²)")
            ax2.plot(raw_df["time"], raw_df["speed"], label="Speed (km/h)")
            # Shade stop periods
            for start, end in stop_periods:
                ax2.axvspan(start, end, alpha=0.2)
            ax2.set_xlabel("Time")
            ax2.set_ylabel("Raw Values")
            ax2.legend()
            plt.xticks(rotation=25)
            st.pyplot(fig2)
        else:
            st.info("Add readings to see the raw time series.")
else:
    # When simulation is running, the UI is updated in the placeholder container
    pass
# Add before the form
progress_pct = len(st.session_state.batch_buffer) / BATCH_SIZE
st.progress(progress_pct, text=f"Batch Progress: {len(st.session_state.batch_buffer)}/{BATCH_SIZE} readings")

# Add near the top of your UI
status = "🟢 Running Simulation" if st.session_state.running else "⚪ Idle"
st.sidebar.markdown(f"**Status:** {status}")

# Add after the form
st.markdown("""
<style>
.metric-card {
    background-color: #f0f2f6;
    border-radius: 10px;
    padding: 15px;
    margin: 10px 0;
    box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
}
.metric-card h3 {
    margin-top: 0;
    color: #0e1117;
}
.metric-value {
    font-size: 24px;
    font-weight: bold;
    color: #0e1117;
}
.alert-high {
    color: #ff4b4b;
}
.alert-normal {
    color: #09ab3b;
}
</style>
""", unsafe_allow_html=True)

# Then use this style for your metrics
