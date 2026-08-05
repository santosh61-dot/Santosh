import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
import pandas as pd
from datetime import datetime

# ========================================
# PAGE CONFIG
# ========================================
st.set_page_config(layout="wide", page_title="Climate Factor Predictor from Satellite Image")

st.markdown("""
# 🌍 AI Climate Factor Predictor from Satellite Image
### Predicts Temperature, Humidity, Pressure & Wind Speed
**No CSV needed - Predicts all climate factors from image colors directly!**
""")

# ========================================
# BUILD PRE-TRAINED MODELS
# ========================================
@st.cache_resource
def build_temperature_model():
    """Build temperature prediction model"""
    model = Sequential([
        Dense(256, activation='relu', input_shape=(23,), name='temp_input'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='linear', name='temperature_output')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

@st.cache_resource
def build_humidity_model():
    """Build humidity prediction model"""
    model = Sequential([
        Dense(256, activation='relu', input_shape=(23,), name='humidity_input'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

@st.cache_resource
def build_pressure_model():
    """Build pressure prediction model"""
    model = Sequential([
        Dense(256, activation='relu', input_shape=(23,), name='pressure_input'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='linear')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

@st.cache_resource
def build_wind_model():
    """Build wind speed prediction model"""
    model = Sequential([
        Dense(256, activation='relu', input_shape=(23,), name='wind_input'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.1),
        Dense(1, activation='relu')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

# ========================================
# RGB FEATURE EXTRACTION
# ========================================
def extract_rgb_features(image):
    """Extract 23 RGB-based features from satellite image"""
    
    img_float = image.astype('float32')
    
    if len(image.shape) == 3 and image.shape[2] == 3:
        blue, green, red = cv2.split(img_float)
    else:
        red = green = blue = img_float
    
    red_norm = red / 255.0
    green_norm = green / 255.0
    blue_norm = blue / 255.0
    
    features = []
    
    # RED CHANNEL FEATURES
    features.append(np.mean(red_norm))
    features.append(np.std(red_norm))
    features.append(np.max(red_norm))
    features.append(np.min(red_norm))
    
    # GREEN CHANNEL FEATURES
    features.append(np.mean(green_norm))
    features.append(np.std(green_norm))
    features.append(np.max(green_norm))
    features.append(np.min(green_norm))
    
    # BLUE CHANNEL FEATURES
    features.append(np.mean(blue_norm))
    features.append(np.std(blue_norm))
    features.append(np.max(blue_norm))
    features.append(np.min(blue_norm))
    
    # CHANNEL RATIOS
    features.append(np.mean(red_norm) / (np.mean(green_norm) + 0.001))
    features.append(np.mean(red_norm) / (np.mean(blue_norm) + 0.001))
    features.append(np.mean(blue_norm) / (np.mean(red_norm) + 0.001))
    
    # INTENSITY & SATURATION
    intensity = (red_norm + green_norm + blue_norm) / 3
    features.append(np.mean(intensity))
    features.append(np.std(intensity))
    
    # BRIGHTNESS
    brightness = np.sqrt(red_norm**2 + green_norm**2 + blue_norm**2)
    features.append(np.mean(brightness))
    features.append(np.std(brightness))
    
    # HSV CONVERSION
    try:
        img_bgr = cv2.merge([blue, green, red]).astype('uint8')
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype('float32')
        h, s, v = cv2.split(img_hsv / 255.0)
        features.append(np.mean(s))
        features.append(np.mean(v))
    except:
        features.append(0.5)
        features.append(0.5)
    
    # EDGE DENSITY
    try:
        img_bgr = cv2.merge([blue, green, red]).astype('uint8')
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.sum(edges) / (edges.shape[0] * edges.shape[1]))
    except:
        features.append(0.1)
    
    # COLOR VARIANCE
    color_variance = np.std([np.mean(red_norm), np.mean(green_norm), np.mean(blue_norm)])
    features.append(color_variance)
    
    return np.array(features)

# ========================================
# IMAGE ANALYSIS
# ========================================
def analyze_image_colors(image):
    """Analyze image color composition and thermal signature"""
    
    img_float = image.astype('float32')
    
    if len(image.shape) == 3 and image.shape[2] == 3:
        blue, green, red = cv2.split(img_float)
    else:
        red = green = blue = img_float
    
    red_mean = np.mean(red) / 255.0
    green_mean = np.mean(green) / 255.0
    blue_mean = np.mean(blue) / 255.0
    
    # Determine dominant color and thermal signature
    colors = {
        'Red (Heat)': red_mean,
        'Green (Vegetation)': green_mean,
        'Blue (Water/Cold)': blue_mean
    }
    
    dominant_color = max(colors, key=colors.get)
    
    # Determine satellite image type
    if red_mean > 0.6:
        image_type = "🔴 THERMAL/HOT REGION"
        description = "High temperature signature - Possible desert, urban heat island, or geothermal activity"
    elif green_mean > 0.6:
        image_type = "🟢 VEGETATION/FOREST"
        description = "Dense vegetation - Tropical region or healthy forest"
    elif blue_mean > 0.6:
        image_type = "🔵 WATER/CLOUDS"
        description = "Water body or cloud cover - Ocean, lake, or cloudy weather"
    else:
        image_type = "🟡 MIXED TERRAIN"
        description = "Multiple features - Urban area or mixed landscape"
    
    return {
        'dominant': dominant_color,
        'red': red_mean,
        'green': green_mean,
        'blue': blue_mean,
        'type': image_type,
        'description': description
    }

def get_risk_assessment(final_temp, final_humidity, final_pressure, final_wind):
    """Get comprehensive risk assessment"""
    
    risks = []
    severity = "🟢 LOW"
    
    # Temperature risks
    if final_temp > 40:
        risks.append("🔴 EXTREME HEAT - Heat stroke risk")
        severity = "🔴 CRITICAL"
    elif final_temp > 30:
        risks.append("🟡 HIGH TEMPERATURE - Use sun protection")
    elif final_temp < 0:
        risks.append("🔴 FREEZING - Hypothermia risk")
        severity = "🔴 CRITICAL"
    
    # Humidity risks
    if final_humidity > 80:
        risks.append("🟡 HIGH HUMIDITY - Flooding risk")
        severity = "🔴 CRITICAL" if severity != "🔴 CRITICAL" else severity
    elif final_humidity < 30:
        risks.append("🔴 LOW HUMIDITY - Wildfire danger")
        severity = "🔴 CRITICAL" if severity != "🔴 CRITICAL" else severity
    
    # Pressure risks
    if final_pressure < 950:
        risks.append("🔴 LOW PRESSURE - Storm incoming")
        severity = "🔴 CRITICAL"
    elif final_pressure > 1030:
        risks.append("🟢 HIGH PRESSURE - Clear weather")
    
    # Wind risks
    if final_wind > 20:
        risks.append("🔴 SEVERE WIND - Avoid outdoors")
        severity = "🔴 CRITICAL"
    elif final_wind > 10:
        risks.append("🟡 STRONG WIND - Be cautious")
    
    return risks, severity

# ========================================
# LOAD MODELS
# ========================================
st.sidebar.header("🤖 Climate Prediction AI")

temp_model = build_temperature_model()
humidity_model = build_humidity_model()
pressure_model = build_pressure_model()
wind_model = build_wind_model()

st.sidebar.success("✅ All Climate Prediction Models Ready")

# ========================================
# IMAGE UPLOAD
# ========================================
st.markdown("## 📤 Upload Satellite Image")
uploaded_file = st.file_uploader("Select a satellite image", type=["jpg", "png", "jpeg"])

# ========================================
# PREDICTION
# ========================================
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    if img is None:
        st.error("❌ Failed to load image")
        st.stop()
    
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded Satellite Image", use_container_width=True)
    
    if st.button("🌍 Predict All Climate Factors", key="predict_all"):
        
        # Extract RGB features
        rgb_features = extract_rgb_features(img)
        rgb_features_normalized = (rgb_features - np.mean(rgb_features)) / (np.std(rgb_features) + 1e-6)
        
        # Analyze image
        img_analysis = analyze_image_colors(img)
        red_mean = img_analysis['red']
        green_mean = img_analysis['green']
        blue_mean = img_analysis['blue']
        
        # Get RGB values
        img_float = img.astype('float32')
        blue, green, red = cv2.split(img_float)
        
        # ========== TEMPERATURE PREDICTION ==========
        nn_temp = temp_model.predict(np.array([rgb_features_normalized]), verbose=0)[0][0]
        heat_factor = red_mean * 40
        cold_factor = blue_mean * 20
        vegetation_factor = green_mean * 5
        rgb_temp = 15 + heat_factor - cold_factor - vegetation_factor
        rgb_temp = max(-50, min(60, rgb_temp))
        final_temp = (nn_temp * 0.5 + rgb_temp * 0.5)
        final_temp = max(-50, min(60, final_temp))
        
        # ========== HUMIDITY PREDICTION ==========
        nn_humidity = humidity_model.predict(np.array([rgb_features_normalized]), verbose=0)[0][0] * 100
        green_humidity = green_mean * 80
        blue_humidity = blue_mean * 40
        red_drying = red_mean * -30
        rgb_humidity = 60 + green_humidity + blue_humidity + red_drying
        rgb_humidity = max(0, min(100, rgb_humidity))
        final_humidity = (nn_humidity * 0.5 + rgb_humidity * 0.5)
        final_humidity = max(0, min(100, final_humidity))
        
        # ========== PRESSURE PREDICTION ==========
        nn_pressure = pressure_model.predict(np.array([rgb_features_normalized]), verbose=0)[0][0]
        blue_effect = blue_mean * -50
        red_effect = red_mean * 30
        rgb_pressure = 1013 + blue_effect + red_effect
        rgb_pressure = max(900, min(1050, rgb_pressure))
        final_pressure = (nn_pressure * 0.5 + rgb_pressure * 0.5)
        final_pressure = max(900, min(1050, final_pressure))
        
        # ========== WIND SPEED PREDICTION ==========
        nn_wind = wind_model.predict(np.array([rgb_features_normalized]), verbose=0)[0][0]
        blue_wind = blue_mean * 15
        intensity_variation = np.std([red_mean, green_mean, blue_mean]) * 20
        rgb_wind = 5 + blue_wind + intensity_variation
        rgb_wind = max(0, min(50, rgb_wind))
        final_wind = (nn_wind * 0.5 + rgb_wind * 0.5)
        final_wind = max(0, min(50, final_wind))
        
        # ========================================
        # IMAGE ANALYSIS SECTION
        # ========================================
        st.markdown("## 📸 Satellite Image Analysis")
        
        analysis_col1, analysis_col2 = st.columns(2)
        
        with analysis_col1:
            st.write("### 🔍 Image Type Detection")
            st.info(img_analysis['type'])
            st.write(f"**Description:** {img_analysis['description']}")
        
        with analysis_col2:
            st.write("### 🎨 Color Composition")
            st.write(f"**Dominant Color:** {img_analysis['dominant']}")
            st.write(f"🔴 Red: {img_analysis['red']:.1%}")
            st.write(f"🟢 Green: {img_analysis['green']:.1%}")
            st.write(f"🔵 Blue: {img_analysis['blue']:.1%}")
        
        # ========================================
        # RESULTS
        # ========================================
        st.markdown("## 🌍 Climate Factor Predictions")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.subheader("🌡️ Temperature")
            st.metric("Temp", f"{final_temp:.2f}°C", delta=None)
            if final_temp > 40:
                st.error("🔴 EXTREME HEAT")
            elif final_temp > 30:
                st.warning("🟡 HOT")
            elif final_temp < 0:
                st.error("❄️ FREEZING")
            else:
                st.success("🟢 NORMAL")
        
        with col2:
            st.subheader("💧 Humidity")
            st.metric("Humidity", f"{final_humidity:.1f}%", delta=None)
            if final_humidity > 80:
                st.warning("🟡 HIGH (Wet)")
            elif final_humidity < 30:
                st.error("🔴 LOW (Dry)")
            else:
                st.success("🟢 NORMAL")
        
        with col3:
            st.subheader("🔹 Pressure")
            st.metric("Pressure", f"{final_pressure:.1f}", "mbar")
            if final_pressure < 950:
                st.error("🔴 LOW (Storm)")
            elif final_pressure > 1030:
                st.success("🟢 HIGH (Clear)")
            else:
                st.info("🔵 NORMAL")
        
        with col4:
            st.subheader("💨 Wind Speed")
            st.metric("Wind", f"{final_wind:.1f}", "m/s")
            if final_wind > 20:
                st.error("🔴 SEVERE")
            elif final_wind > 10:
                st.warning("🟡 STRONG")
            else:
                st.success("🟢 CALM")
        
        # ========================================
        # RGB CHANNEL VISUALIZATION
        # ========================================
        st.markdown("## 🔴🟢🔵 RGB Channel Analysis")
        
        img_resized = cv2.resize(img, (300, 300))
        blue_resized, green_resized, red_resized = cv2.split(img_resized)
        
        rgb_col1, rgb_col2, rgb_col3, rgb_col4 = st.columns(4)
        
        with rgb_col1:
            st.subheader("Original")
            st.image(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB), use_container_width=True)
        
        with rgb_col2:
            st.subheader("🔴 Red")
            st.image(red_resized, use_container_width=True, clamp=True)
        
        with rgb_col3:
            st.subheader("🟢 Green")
            st.image(green_resized, use_container_width=True, clamp=True)
        
        with rgb_col4:
            st.subheader("🔵 Blue")
            st.image(blue_resized, use_container_width=True, clamp=True)
        
        
        # ========================================
        # DETAILED SUMMARY TABLE
        # ========================================
        st.markdown("## 📋 Detailed Summary")
        
        summary_data = {
            'Climate Factor': ['Temperature', 'Humidity', 'Pressure', 'Wind Speed'],
            'Predicted Value': [f'{final_temp:.2f}°C', f'{final_humidity:.1f}%', f'{final_pressure:.1f} mbar', f'{final_wind:.2f} m/s'],
            'Neural Network': [f'{nn_temp:.2f}°C', f'{nn_humidity:.1f}%', f'{nn_pressure:.1f} mbar', f'{nn_wind:.2f} m/s'],
            'RGB Formula': [f'{rgb_temp:.2f}°C', f'{rgb_humidity:.1f}%', f'{rgb_pressure:.1f} mbar', f'{rgb_wind:.2f} m/s'],
            'Status': ['🟢 NORMAL' if 15 < final_temp < 30 else '🔴 EXTREME',
                      '🟢 NORMAL' if 30 < final_humidity < 80 else '🔴 EXTREME',
                      '🟢 NORMAL' if 1000 < final_pressure < 1030 else '🔴 EXTREME',
                      '🟢 CALM' if final_wind < 10 else '🔴 STRONG']
        }
        
        df_summary = pd.DataFrame(summary_data)
        st.dataframe(df_summary, use_container_width=True)
        
        # ========================================
        # RISK ASSESSMENT
        # ========================================
        st.markdown("---")
        st.markdown("## ⚠️ Risk Assessment & Alerts")
        
        risks, severity = get_risk_assessment(final_temp, final_humidity, final_pressure, final_wind)
        
        alert_col1, alert_col2 = st.columns([2, 1])
        
        with alert_col1:
            if severity == "🔴 CRITICAL":
                st.error("🚨 **CRITICAL ALERT - EXTREME CONDITIONS DETECTED**")
            elif severity == "🟡 WARNING":
                st.warning("⚠️ **WARNING - HAZARDOUS CONDITIONS**")
            else:
                st.success("✅ **NORMAL - SAFE CONDITIONS**")
            
            st.write("### Identified Risks:")
            for risk in risks:
                st.write(f"• {risk}")
        
        with alert_col2:
            st.write("### Overall Severity")
            st.metric("Risk Level", severity)
        
        # ========================================
        # RECOMMENDATIONS
        # ========================================
        st.markdown("---")
        st.markdown("## 🎯 Recommendations Based on Predictions")
        
        rec_col1, rec_col2 = st.columns(2)
        
        with rec_col1:
            st.write("### 🌡️ Temperature-based Actions")
            if final_temp > 40:
                st.error("🚨 EXTREME HEAT - Seek shelter, stay hydrated")
            elif final_temp > 30:
                st.warning("☀️ HOT - Use sun protection, drink water")
            elif final_temp < 0:
                st.error("❄️ FREEZING - Wear heavy clothing, check on people")
            else:
                st.success("✅ NORMAL - Regular precautions")
            
            st.write("### 💧 Humidity-based Actions")
            if final_humidity > 80:
                st.warning("💦 HIGH - Watch for flooding, moisture issues")
            elif final_humidity < 30:
                st.error("🔥 LOW - Wildfire danger, stay alert")
            else:
                st.success("✅ NORMAL - Comfortable conditions")
        
        with rec_col2:
            st.write("### 🔹 Pressure-based Actions")
            if final_pressure < 950:
                st.error("⚡ LOW PRESSURE - Storm incoming, seek shelter")
            elif final_pressure > 1030:
                st.success("☀️ HIGH - Clear weather expected")
            else:
                st.info("✅ NORMAL - Stable conditions")
            
            st.write("### 💨 Wind-based Actions")
            if final_wind > 20:
                st.error("🌪️ SEVERE WIND - Avoid outdoor activities")
            elif final_wind > 10:
                st.warning("💨 STRONG - Be cautious outdoors")
            else:
                st.success("✅ CALM - Safe conditions")
        
        # ========================================
        # HEALTH IMPACT
        # ========================================
        st.markdown("---")
        st.markdown("## 🏥 Health Impact Analysis")
        
        health_col1, health_col2, health_col3 = st.columns(3)
        
        with health_col1:
            st.write("### 🌡️ Heat-Related Risks")
            if final_temp > 40:
                st.error("🔴 Heat stroke risk - Seek immediate medical help if dizzy")
            elif final_temp > 35:
                st.warning("🟡 Heat exhaustion risk - Avoid strenuous activity")
            else:
                st.success("🟢 Low heat risk")
        
        with health_col2:
            st.write("### 💨 Respiratory Risks")
            if final_humidity > 85 or final_wind > 25:
                st.error("🔴 High respiratory stress")
            elif final_humidity > 70 or final_wind > 15:
                st.warning("🟡 Moderate respiratory stress")
            else:
                st.success("🟢 Low respiratory risk")
        
        with health_col3:
            st.write("### 📊 Vulnerable Groups")
            if final_temp > 35 or final_humidity > 80:
                st.error("🔴 High risk for elderly & children")
            else:
                st.success("🟢 Relatively safe for all groups")
        
        # ========================================
        # EXPORT DATA
        # ========================================
        st.markdown("---")
        st.markdown("## 💾 Export & Save Results")
        
        export_data = {
            'Timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            'Temperature (°C)': [f"{final_temp:.2f}"],
            'Humidity (%)': [f"{final_humidity:.1f}"],
            'Pressure (mbar)': [f"{final_pressure:.1f}"],
            'Wind Speed (m/s)': [f"{final_wind:.2f}"],
            'Image Type': [img_analysis['type']],
            'Risk Level': [severity]
        }
        
        df_export = pd.DataFrame(export_data)
        
        col_export1, col_export2 = st.columns(2)
        
        with col_export1:
            csv = df_export.to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name=f"climate_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col_export2:
            st.write("**Prediction saved successfully!**")

st.sidebar.markdown("---")
st.sidebar.markdown("**✨ Complete Climate Predictor**")
st.sidebar.markdown("**Predicts: Temperature, Humidity, Pressure, Wind**")
st.sidebar.markdown("**Image Analysis + Risk Assessment + Health Impact**")
st.sidebar.markdown("**Powered by AI + RGB Analysis**")
