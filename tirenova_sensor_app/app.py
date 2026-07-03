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

# ----------------------
# Tire Health Logic
# ----------------------
def calculate_tire_health(avg_vals):
    # Temperature Score (ideal 30-45)
    temp = avg_vals.get('inside_temp', avg_vals.get('avg_inside_temp', 35))
    if 30 <= temp <= 45:
        temp_score = 100
    elif temp < 30:
        temp_score = max(0, 100 - (30 - temp) * 2)
    else:
        temp_score = max(0, 100 - (temp - 45) * 2)
        
    # Pressure Score (ideal 30-35)
    pressure = avg_vals.get('pressure', avg_vals.get('avg_pressure', 32))
    if 30 <= pressure <= 35:
        press_score = 100
    elif pressure < 30:
        press_score = max(0, 100 - (30 - pressure) * 3)
    else:
        press_score = max(0, 100 - (pressure - 35) * 3)
        
    # Road Condition Score (Vibration)
    vib = avg_vals.get('vibration', avg_vals.get('avg_vibration', 0.5))
    if vib < 1.0:
        road_score = 100
    elif vib < 3.0:
        road_score = int(100 - (vib - 1.0) * 15)
    else:
        road_score = max(0, int(60 - (vib - 3.0) * 10))
        
    # Driving Condition Score (Speed)
    speed = avg_vals.get('speed', avg_vals.get('avg_speed', 60))
    if 40 <= speed <= 90:
        drive_score = 100
    elif speed < 40:
        drive_score = max(0, 100 - (40 - speed))
    else:
        drive_score = max(0, 100 - (speed - 90) * 2)
        
    overall = int(round(0.35 * temp_score + 0.30 * press_score + 0.20 * road_score + 0.15 * drive_score))
    
    return {
        "overall": overall,
        "temp_score": int(temp_score),
        "press_score": int(press_score),
        "road_score": int(road_score),
        "drive_score": int(drive_score)
    }

def get_health_status(score):
    if score >= 95: return "Excellent", "🟢", "#4CAF50"
    elif score >= 85: return "Good", "🟢", "#8bc34a"
    elif score >= 70: return "Moderate", "🟡", "#ffeb3b"
    elif score >= 50: return "Warning", "🟠", "#ff9800"
    else: return "Critical", "🔴", "#f44336"

def render_health_card(raw_df, hist_df):
    if raw_df.empty and hist_df.empty:
        return
        
    current_vals = raw_df.iloc[-1] if not raw_df.empty else hist_df.iloc[-1]
    health_data = calculate_tire_health(current_vals)
    
    trend = "→"
    trend_text = "Stable"
    trend_color = "#aaaaaa"
    warning_msg = ""
    
    if not hist_df.empty:
        prev_vals = hist_df.iloc[-1]
        if not raw_df.empty and len(hist_df) > 0:
            prev_vals = hist_df.iloc[-1]
        elif len(hist_df) > 1:
            prev_vals = hist_df.iloc[-2]
            
        prev_health = calculate_tire_health(prev_vals)["overall"]
        diff = health_data["overall"] - prev_health
        
        if diff > 2:
            trend = "↑"
            trend_text = "Improving"
            trend_color = "#4CAF50"
        elif diff < -2:
            trend = "↓"
            trend_text = "Declining"
            trend_color = "#f44336"
            
        if diff <= -5:
            warning_msg = "<div style='margin-top: 10px; color: #f44336; font-weight: bold;'>⚠ Tire health decreased significantly.</div>"

    status_text, icon, color = get_health_status(health_data["overall"])
    
    st.markdown(f"""
    <div style='background-color: #161B22; padding: 20px; border-radius: 14px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); border: 1px solid #30363D; color: white;'>
        <h3 style='margin-top:0; color: #ffffff;'>❤️ Overall Tire Health</h3>
        <div style='display: flex; align-items: baseline; gap: 15px;'>
            <h1 style='color: {color}; margin: 0; font-size: 3rem;'>{icon} {health_data["overall"]}%</h1>
            <h4 style='color: #cccccc; margin: 0;'>{status_text} Condition</h4>
            <span style='color: {trend_color}; font-size: 1.2rem; font-weight: bold;' title='Trend compared to previous batch'>{trend} {trend_text}</span>
        </div>
        <hr style='border-color: #333; margin: 15px 0;'>
        <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px;'>
            <div>
                <p style='margin: 0 0 5px 0; color: #aaa;' title='Ideal: 30°C–45°C'>🌡 Temperature Score: {health_data["temp_score"]}%</p>
                <div style='background-color: #333; border-radius: 10px; height: 10px;'>
                    <div style='background-color: {color}; width: {health_data["temp_score"]}%; height: 10px; border-radius: 10px; transition: width 0.5s ease-in-out;'></div>
                </div>
            </div>
            <div>
                <p style='margin: 0 0 5px 0; color: #aaa;' title='Ideal: 30–35 PSI'>🛞 Pressure Score: {health_data["press_score"]}%</p>
                <div style='background-color: #333; border-radius: 10px; height: 10px;'>
                    <div style='background-color: {color}; width: {health_data["press_score"]}%; height: 10px; border-radius: 10px; transition: width 0.5s ease-in-out;'></div>
                </div>
            </div>
            <div>
                <p style='margin: 0 0 5px 0; color: #aaa;' title='Lower vibration is better'>🛣 Road Condition Score: {health_data["road_score"]}%</p>
                <div style='background-color: #333; border-radius: 10px; height: 10px;'>
                    <div style='background-color: {color}; width: {health_data["road_score"]}%; height: 10px; border-radius: 10px; transition: width 0.5s ease-in-out;'></div>
                </div>
            </div>
            <div>
                <p style='margin: 0 0 5px 0; color: #aaa;' title='Ideal: 40–90 km/h'>⚡ Driving Condition Score: {health_data["drive_score"]}%</p>
                <div style='background-color: #333; border-radius: 10px; height: 10px;'>
                    <div style='background-color: {color}; width: {health_data["drive_score"]}%; height: 10px; border-radius: 10px; transition: width 0.5s ease-in-out;'></div>
                </div>
            </div>
        </div>
        <div style='margin-top: 15px;'>
            <p style='color: #aaa; margin:0;'>Overall Status: <strong style='color: {color};'>{icon} {status_text}</strong></p>
            {warning_msg}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------
# AI Recommendation Logic
# ----------------------
def generate_ai_recommendations(avg_vals, risk_scenario="SAFE"):
    temp = avg_vals.get('inside_temp', 35)
    pressure = avg_vals.get('pressure', 32)
    vib = avg_vals.get('vibration', 0.5)
    speed = avg_vals.get('speed', 60)
    
    issues_count = 0
    analysis = []
    recommendations = []
    alerts = []
    
    # Temperature Logic
    if temp > 80:
        issues_count += 1
        analysis.append("Tire temperature is critically high.")
        recommendations.append("Reduce speed and stop if temperature continues increasing.")
        alerts.append(("High Tire Temperature", "Temperature exceeded safe limit. Recommended Action: Reduce speed.", "#f44336"))
    elif temp >= 60:
        issues_count += 1
        analysis.append("Tire temperature is elevated.")
        recommendations.append("Drive cautiously.")
    else:
        analysis.append("Tire temperature is stable.")
        
    # Pressure Logic
    if pressure < 28:
        issues_count += 1
        analysis.append("Tire pressure is too low.")
        recommendations.append("Inflate tire immediately.")
        alerts.append(("Low Pressure", "Inflate tire immediately.", "#ff9800"))
    elif pressure > 38:
        issues_count += 1
        analysis.append("Tire pressure is too high.")
        recommendations.append("Reduce pressure.")
    elif 30 <= pressure <= 35:
        analysis.append("Pressure is within the recommended optimal range.")
    else:
        analysis.append("Pressure is normal.")
        
    # Road Condition (Vibration)
    if vib < 1.0:
        analysis.append("Road vibration indicates a smooth road.")
    elif vib < 3.0:
        analysis.append("Road has minor unevenness.")
    else:
        issues_count += 1
        analysis.append("Road is rough.")
        recommendations.append("Drive slowly.")
        alerts.append(("Rough Road Detected", "Reduce speed.", "#ff9800"))
        
    # Speed Logic
    if 40 <= speed <= 90:
        analysis.append("Current speed is safe.")
    elif speed > 120:
        issues_count += 1
        analysis.append("Speed is excessively high.")
        recommendations.append("Reduce speed immediately.")
    else:
        analysis.append("Current speed is moderate.")
        
    # Burst Risk
    if risk_scenario == "HIGH RISK":
        issues_count += 2
        analysis.append("High burst probability detected by AI model.")
    else:
        analysis.append("No immediate burst risk detected.")
        
    # Priority
    if issues_count == 0:
        priority = "LOW"
        priority_color = "#4CAF50" # Green
        condition = "All tire parameters are within acceptable limits."
        if not recommendations:
            recommendations = [
                "Continue driving normally.",
                "Maintain current tire pressure.",
                "Inspect tires after 500 km.",
                "Avoid prolonged speeds above 100 km/h."
            ]
    elif issues_count == 1:
        priority = "MEDIUM"
        priority_color = "#ffb74d" # Orange/Medium
        condition = "Minor issues detected. Exercise caution."
    else:
        priority = "HIGH"
        priority_color = "#f44336" # Red
        condition = "Multiple critical issues detected. Immediate action required."
        
    return {
        "analysis": analysis,
        "recommendations": recommendations,
        "alerts": alerts,
        "condition": condition,
        "priority": priority,
        "priority_color": priority_color
    }

def render_ai_recommendation_panel(raw_df, hist_df):
    if raw_df.empty and hist_df.empty:
        return
        
    current_vals = raw_df.iloc[-1] if not raw_df.empty else hist_df.iloc[-1]
    
    risk_scenario = "SAFE"
    if not hist_df.empty:
        risk_scenario = hist_df.iloc[-1].get("overall_scenario", "SAFE")
        if risk_scenario != "HIGH RISK":
            risk_label = hist_df.iloc[-1].get("risk_label", "")
            if "HIGH RISK" in str(risk_label):
                risk_scenario = "HIGH RISK"
                
    ai_rec = generate_ai_recommendations(current_vals, risk_scenario)
    
    # Build HTML for analysis
    analysis_html = "".join([f"<li style='margin-bottom: 8px;'>{item}</li>" for item in ai_rec["analysis"]])
    
    # Build HTML for recommendations
    recs_html = "".join([f"<li style='margin-bottom: 8px; color: #4fc3f7;'>✔ {item}</li>" for item in ai_rec["recommendations"]])
    
    # Build HTML for alerts
    alerts_html = ""
    for title, msg, color in ai_rec["alerts"]:
        alerts_html += f"<div style='background-color: {color}22; border-left: 4px solid {color}; padding: 10px; margin-bottom: 10px; border-radius: 4px;'><h4 style='color: {color}; margin: 0 0 5px 0;'>⚠ {title}</h4><p style='margin: 0; color: #ddd;'>{msg}</p></div>"
        
    st.markdown(f"""
    <div style='background-color: #161B22; backdrop-filter: blur(10px); padding: 20px; border-radius: 14px; margin-bottom: 25px; border: 1px solid #30363D; box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37); color: white;'>
        <h3 style='margin-top:0; color: #ffffff; border-bottom: 1px solid #30363D; padding-bottom: 10px;'>🤖 AI Recommendation</h3>
        <div style='margin-top: 15px;'>
            <h4 style='color: #4CAF50; margin-bottom: 5px;'>🟢 Current Condition</h4>
            <p style='color: #ddd; margin-top: 0;'>{ai_rec["condition"]}</p>
        </div>
        <div style='margin-top: 20px;'>
            <h4 style='color: #ffb74d; margin-bottom: 5px;'>📊 AI Analysis</h4>
            <ul style='color: #ddd; padding-left: 20px; list-style-type: disc;'>
                {analysis_html}
            </ul>
        </div>
        <div style='margin-top: 20px;'>
            <h4 style='color: #29b6f6; margin-bottom: 5px;'>💡 Recommendations</h4>
            <ul style='color: #ddd; padding-left: 0; list-style-type: none;'>
                {recs_html}
            </ul>
        </div>
        <div style='margin-top: 20px;'>
            {alerts_html}
        </div>
        <div style='margin-top: 20px; padding-top: 15px; border-top: 1px solid #30363D; display: flex; justify-content: space-between; align-items: center;'>
            <span style='color: #B0B8C5; font-weight: bold;'>⚠ Priority</span>
            <span style='background-color: {ai_rec["priority_color"]}33; color: {ai_rec["priority_color"]}; padding: 5px 15px; border-radius: 20px; font-weight: bold; font-size: 0.9em; border: 1px solid {ai_rec["priority_color"]}'>
                {ai_rec["priority"]}
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------
# AI Prediction Confidence Logic
# ----------------------
@st.cache_resource
def load_risk_model():
    model_path = os.path.join("models", "risk_predictor.pkl")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

def calculate_burst_probability_and_confidence(current_vals, prev_vals=None):
    temp = current_vals.get('inside_temp', 35)
    pressure = current_vals.get('pressure', 32)
    vib = current_vals.get('vibration', 0.5)
    speed = current_vals.get('speed', 60)
    
    # Temperature Risk (ideal 30-45)
    if temp < 30: temp_risk = max(0, (30 - temp) * 2)
    elif temp > 45: temp_risk = min(100, (temp - 45) * 3)
    else: temp_risk = 0
        
    # Pressure Risk (ideal 30-35)
    if pressure < 30: press_risk = min(100, (30 - pressure) * 10)
    elif pressure > 35: press_risk = min(100, (pressure - 35) * 10)
    else: press_risk = 0
        
    # Vibration Risk (ideal < 1.0)
    if vib < 1.0: vib_risk = 0
    else: vib_risk = min(100, (vib - 1.0) * 25)
        
    # Speed Risk (ideal 40-90)
    if speed < 40: speed_risk = 0
    elif speed > 90: speed_risk = min(100, (speed - 90) * 2)
    else: speed_risk = 0
        
    # Burst Probability
    burst_prob = (temp_risk * 0.35) + (press_risk * 0.30) + (vib_risk * 0.20) + (speed_risk * 0.15)
    burst_prob = max(0, min(100, burst_prob))
    
    model = load_risk_model()
    confidence = 90.0 # Default fallback
    prediction = "SAFE"
    
    if model is not None:
        try:
            temp_diff = current_vals.get('inside_temp', 35) - current_vals.get('outside_temp', 25)
            X = pd.DataFrame([{
                'inside_temp': float(current_vals.get('inside_temp', 35)),
                'outside_temp': float(current_vals.get('outside_temp', 25)),
                'temp_diff': float(temp_diff),
                'pressure': float(current_vals.get('pressure', 32)),
                'vibration': float(current_vals.get('vibration', 0.5)),
                'speed': float(current_vals.get('speed', 60))
            }])
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
                confidence = max(probs) * 100
                pred_val = int(model.predict(X)[0])
            else:
                pred_val = int(model.predict(X)[0])
                confidence = 100 - burst_prob if pred_val == 0 else burst_prob
                if confidence < 50: confidence += 50
                
            prediction = "HIGH RISK ⚠️" if pred_val == 1 else "SAFE ✅"
        except Exception:
            prediction = "HIGH RISK ⚠️" if burst_prob > 50 else "SAFE ✅"
            confidence = 100 - burst_prob if burst_prob < 50 else burst_prob
    else:
        prediction = "HIGH RISK ⚠️" if burst_prob > 50 else "SAFE ✅"
        confidence = 100 - burst_prob if burst_prob < 50 else burst_prob
        
    # Calculate previous burst probability for trend
    prev_burst_prob = None
    if prev_vals is not None:
        p_temp = prev_vals.get('inside_temp', 35)
        p_pressure = prev_vals.get('pressure', 32)
        p_vib = prev_vals.get('vibration', 0.5)
        p_speed = prev_vals.get('speed', 60)
        
        if p_temp < 30: p_temp_risk = max(0, (30 - p_temp) * 2)
        elif p_temp > 45: p_temp_risk = min(100, (p_temp - 45) * 3)
        else: p_temp_risk = 0
            
        if p_pressure < 30: p_press_risk = min(100, (30 - p_pressure) * 10)
        elif p_pressure > 35: p_press_risk = min(100, (p_pressure - 35) * 10)
        else: p_press_risk = 0
            
        if p_vib < 1.0: p_vib_risk = 0
        else: p_vib_risk = min(100, (p_vib - 1.0) * 25)
            
        if p_speed < 40: p_speed_risk = 0
        elif p_speed > 90: p_speed_risk = min(100, (p_speed - 90) * 2)
        else: p_speed_risk = 0
            
        prev_burst_prob = (p_temp_risk * 0.35) + (p_press_risk * 0.30) + (p_vib_risk * 0.20) + (p_speed_risk * 0.15)
        prev_burst_prob = max(0, min(100, prev_burst_prob))
        
    return burst_prob, confidence, prediction, prev_burst_prob

def get_burst_risk_level(prob):
    if prob <= 10: return "Very Low", "🟢", "#4CAF50" # Green
    elif prob <= 25: return "Low", "🟢", "#8bc34a" # Light Green
    elif prob <= 45: return "Moderate", "🟡", "#ffeb3b" # Yellow
    elif prob <= 70: return "High", "🟠", "#ff9800" # Orange
    else: return "Critical", "🔴", "#f44336" # Red

def render_ai_prediction_confidence(raw_df, hist_df):
    if raw_df.empty and hist_df.empty:
        return
        
    current_vals = raw_df.iloc[-1] if not raw_df.empty else hist_df.iloc[-1]
    
    prev_vals = None
    if not hist_df.empty:
        if not raw_df.empty and len(hist_df) > 0:
            prev_vals = hist_df.iloc[-1]
        elif len(hist_df) > 1:
            prev_vals = hist_df.iloc[-2]
            
    burst_prob, confidence, prediction, prev_burst_prob = calculate_burst_probability_and_confidence(current_vals, prev_vals)
    
    trend = "➡"
    trend_text = "Stable"
    trend_color = "#aaaaaa"
    trend_val = ""
    
    if prev_burst_prob is not None:
        diff = burst_prob - prev_burst_prob
        if diff > 1.0:
            trend = "⬆"
            trend_text = "Increasing"
            trend_color = "#f44336"
            trend_val = f"+{diff:.1f}%"
        elif diff < -1.0:
            trend = "⬇"
            trend_text = "Decreasing"
            trend_color = "#4CAF50"
            trend_val = f"{diff:.1f}%"
        else:
            trend_val = f"{diff:+.1f}%"
            
    risk_level, risk_icon, risk_color = get_burst_risk_level(burst_prob)
    pred_color = "#4CAF50" if "SAFE" in prediction else "#f44336"
    
    # Generate Explanation
    explanation = []
    temp = current_vals.get('inside_temp', 35)
    if temp < 30: explanation.append("Tire temperature is unusually low.")
    elif temp <= 45: explanation.append("Tire temperature is within the safe operating range.")
    else: explanation.append("Tire temperature is dangerously high.")
        
    pressure = current_vals.get('pressure', 32)
    if pressure < 30: explanation.append("Tire pressure is too low.")
    elif pressure <= 35: explanation.append("Pressure is stable and optimal.")
    else: explanation.append("Tire pressure is too high.")
        
    vib = current_vals.get('vibration', 0.5)
    if vib < 1.0: explanation.append("Road vibration is low.")
    elif vib < 3.0: explanation.append("Road vibration is moderate.")
    else: explanation.append("Road vibration is excessively high.")
        
    speed = current_vals.get('speed', 60)
    if speed <= 90: explanation.append("Vehicle speed is normal and safe.")
    else: explanation.append("Vehicle speed is high, increasing risk.")
        
    if "SAFE" in prediction:
        explanation.append("No abnormal sensor behaviour detected.")
    else:
        explanation.append("Anomalous patterns detected across multiple sensors.")
        
    explanation_html = "".join([f"<li style='margin-bottom: 8px; color: #ddd;'>• {item}</li>" for item in explanation])
    
    st.markdown(f"""
    <div style='background-color: #161B22; backdrop-filter: blur(10px); padding: 20px; border-radius: 14px; margin-bottom: 25px; border: 1px solid #30363D; box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37); color: white;'>
        <h3 style='margin-top:0; color: #ffffff; border-bottom: 1px solid #30363D; padding-bottom: 10px;'>📊 AI Prediction Confidence</h3>
        <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 15px;'>
            <div style='background-color: #161B22; padding: 20px; border-radius: 14px; border: 1px solid #30363D; border-left: 4px solid {pred_color};'>
                <p style='margin: 0 0 5px 0; color: #B0B8C5; font-size: 14px;'>🟢 Current Prediction</p>
                <h2 style='margin: 0; color: {pred_color}; font-size: 36px; font-weight: bold;'>{prediction}</h2>
            </div>
            <div style='background-color: #161B22; padding: 20px; border-radius: 14px; border: 1px solid #30363D; border-left: 4px solid {risk_color};'>
                <p style='margin: 0 0 5px 0; color: #B0B8C5; font-size: 14px;'>🎯 Burst Probability</p>
                <div style='display: flex; align-items: baseline; gap: 10px;'>
                    <h2 style='margin: 0; color: {risk_color};'>{burst_prob:.1f}%</h2>
                    <span style='color: {risk_color}; font-size: 0.9em;'>{risk_icon} {risk_level}</span>
                </div>
            </div>
        </div>
        <div style='margin-top: 25px;'>
            <p style='margin: 0 0 5px 0; color: #aaa;'>🤖 AI Confidence: <strong style='color: #29b6f6;'>{confidence:.1f}%</strong></p>
            <div style='background-color: #333; border-radius: 10px; height: 12px; margin-bottom: 15px;'>
                <div style='background-color: #29b6f6; width: {confidence}%; height: 12px; border-radius: 10px; transition: width 0.5s ease-in-out;'></div>
            </div>
        </div>
        <div style='background-color: #161B22; padding: 20px; border-radius: 14px; border: 1px solid #30363D; margin-top: 20px;'>
            <p style='margin: 0 0 5px 0; color: #B0B8C5; font-size: 14px;'>📈 Risk Trend (vs Previous Batch)</p>
            <div style='display: flex; align-items: baseline; gap: 10px;'>
                <h3 style='margin: 0; color: {trend_color};'>{trend} {trend_text}</h3>
                <span style='color: {trend_color}; font-weight: bold;'>{trend_val}</span>
            </div>
        </div>
        <div style='margin-top: 25px;'>
            <h4 style='color: #ffb74d; margin-bottom: 10px;'>🧠 AI Explanation</h4>
            <p style='color: #eee; margin-top: 0; margin-bottom: 10px;'>Prediction is <strong style='color: {pred_color};'>{prediction.replace(' ⚠️','').replace(' ✅','')}</strong> because:</p>
            <ul style='list-style-type: none; padding-left: 0;'>
                {explanation_html}
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Add auto-refresh when not in simulation mode
if "running" not in st.session_state or not st.session_state.running:
    st_autorefresh(interval=5000, key="datarefresh")

st.set_page_config(page_title="Tirenova Sensor Monitor", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {text-align: center; color: #1E88E5; margin-bottom: 0;}
    .sub-header {text-align: center; color: #B0B8C5; margin-top: 0;}
    
    /* Apply dark theme to Streamlit metrics */
    div[data-testid="metric-container"], .stMetric {
        background-color: #161B22 !important;
        border: 1px solid #30363D !important;
        border-radius: 14px !important;
        padding: 20px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3) !important;
        color: white !important;
    }
    
    /* Metric Labels */
    div[data-testid="metric-container"] > label, .stMetric label, div[data-testid="metric-container"] p {
        color: #B0B8C5 !important;
        font-size: 14px !important;
    }
    
    /* Metric Values */
    div[data-testid="metric-container"] > div[data-testid="stMetricValue"], .stMetric div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 36px !important;
        font-weight: bold !important;
    }
    
    /* Ensure markdown cards text is visible and layout container has no white bg */
    .stMarkdown p {
        color: #FFFFFF;
    }
    .block-container, div[data-testid="stVerticalBlock"] > div {
        background-color: transparent !important;
    }
    
    .metric-row {margin-bottom: 20px;}
    .status-indicator {font-size: 18px; font-weight: bold; margin-bottom: 10px;}
    .running {color: #4CAF50;}
    .idle {color: #B0B8C5;}
    .download-btn {background-color: #1E88E5; color: white; padding: 10px; border-radius: 5px;}
    
    /* Fix chart container */
    .chart-container {
        background-color: #161B22 !important; 
        padding: 20px !important; 
        border-radius: 14px !important; 
        box-shadow: 0 4px 6px rgba(0,0,0,0.3) !important;
        border: 1px solid #30363D !important;
        color: white !important;
    }
    
    /* Alert cards styling */
    .alert-high {
        color: #FFFFFF !important; 
        font-weight: bold; 
        background-color: #161B22 !important; 
        padding: 20px !important; 
        border-radius: 14px !important;
        border: 1px solid #30363D !important;
        border-left: 4px solid #F44336 !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3) !important;
    }
    
    .alert-normal {
        color: #FFFFFF !important; 
        font-weight: bold; 
        background-color: #161B22 !important; 
        padding: 20px !important; 
        border-radius: 14px !important;
        border: 1px solid #30363D !important;
        border-left: 4px solid #4CAF50 !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3) !important;
    }
    
    .progress-label {font-size: 14px; margin-bottom: 5px; color: #B0B8C5;}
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
            render_health_card(raw_df, hist_df)
            render_ai_recommendation_panel(raw_df, hist_df)
            render_ai_prediction_confidence(raw_df, hist_df)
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
                    plt.close(fig1)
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
                    plt.close(fig2)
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
    render_health_card(raw_df, hist_df)
    render_ai_recommendation_panel(raw_df, hist_df)
    render_ai_prediction_confidence(raw_df, hist_df)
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
            plt.close(fig1)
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
            plt.close(fig2)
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
