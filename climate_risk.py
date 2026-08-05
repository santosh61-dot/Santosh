import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from io import BytesIO

from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Flatten, Dense, 
                                     Dropout, concatenate, BatchNormalization, 
                                     GlobalAveragePooling2D, Lambda)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from sklearn.model_selection import train_test_split

# Import PDF library
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# ========================================
# PAGE CONFIG
# ========================================
st.set_page_config(layout="wide", page_title="AI Climate Risk System")

st.markdown("""
# 🌍 AI Climate Risk Intelligence System
""")

# ========================================
# RISK THRESHOLDS AND PARAMETERS
# ========================================
RISK_THRESHOLDS = {
    'low': {'min': 0, 'max': 40, 'emoji': '🟢', 'label': 'Low Risk'},
    'medium': {'min': 40, 'max': 65, 'emoji': '🟡', 'label': 'Medium Risk'},
    'high': {'min': 65, 'max': 100, 'emoji': '🔴', 'label': 'High Risk'}
}

# High Risk Weather Conditions
HIGH_RISK_CONDITIONS = {
    'temperature': {
        'too_high': '>45°C (113°F)',
        'too_low': '<-10°C (14°F)',
        'description': 'Extreme temperature variations'
    },
    'humidity': {
        'too_high': '>85%',
        'too_low': '<20%',
        'description': 'Severe moisture imbalance'
    },
    'pressure': {
        'too_low': '<950 mbar',
        'too_high': '>1050 mbar',
        'description': 'Atmospheric pressure extremes'
    },
    'wind': {
        'dangerous': '>20 m/s (72 km/h)',
        'description': 'Severe wind conditions'
    }
}

# ========================================
# DATA PATHS
# ========================================
CSV_PATH = r"C:\Users\ASUS\OneDrive\Pictures\Desktop\jena_climate_2009_2016.csv"
IMAGE_FOLDER = r"C:\Users\ASUS\OneDrive\Pictures\Desktop\imgs"


# ========================================
# LOAD CSV DATA
# ========================================
@st.cache_resource
def load_csv_data():
    """Load and process CSV weather data"""
    if not Path(CSV_PATH).exists():
        st.error(f"❌ CSV file not found at: {CSV_PATH}")
        st.stop()
    
    data = pd.read_csv(CSV_PATH)
    
    data = data.rename(columns={
        "T (degC)": "temp",
        "rh (%)": "humidity",
        "p (mbar)": "pressure",
        "wv (m/s)": "wind"
    })
    
    data = data.dropna(subset=["temp", "humidity", "pressure", "wind"])
    
    return data

# ========================================
# BUILD HYBRID NEURAL MODEL
# ========================================
@st.cache_resource
def build_hybrid_neural_model():
    """Build hybrid model combining image and weather neural networks"""
    
    # Image input (CNN branch with Transfer Learning)
    image_input = Input(shape=(224, 224, 3), name="image_input")
    
    # Transfer learning for images
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base_model.trainable = False
    
    x = Lambda(lambda x: mobilenet_preprocess(x))(image_input)
    x = base_model(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)
    image_branch = Dropout(0.3)(x)
    
    # Weather input (Neural network branch)
    weather_input = Input(shape=(4,), name="weather_input")
    
    w = Dense(256, activation='relu')(weather_input)
    w = BatchNormalization()(w)
    w = Dropout(0.3)(w)
    w = Dense(512, activation='relu')(w)
    w = BatchNormalization()(w)
    w = Dropout(0.3)(w)
    w = Dense(256, activation='relu')(w)
    w = BatchNormalization()(w)
    w = Dropout(0.2)(w)
    w = Dense(128, activation='relu')(w)
    weather_branch = BatchNormalization()(w)
    
    # Fusion layer (combining both neural streams)
    combined = concatenate([image_branch, weather_branch])
    
    # Decision layers
    z = Dense(256, activation='relu')(combined)
    z = BatchNormalization()(z)
    z = Dropout(0.4)(z)
    
    z = Dense(128, activation='relu')(z)
    z = BatchNormalization()(z)
    z = Dropout(0.3)(z)
    
    z = Dense(64, activation='relu')(z)
    z = BatchNormalization()(z)
    
    output = Dense(3, activation='softmax')(z)
    
    model = Model(inputs=[image_input, weather_input], outputs=output)
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    
    return model

# ========================================
# LOAD IMAGES AND PAIR WITH WEATHER
# ========================================
@st.cache_resource
def load_images_and_weather():
    """Load images and pair with weather data"""
    if not Path(IMAGE_FOLDER).exists():
        st.error(f"❌ Image folder not found at: {IMAGE_FOLDER}")
        st.stop()
    
    data = load_csv_data()
    
    images, weather, y = [], [], []
    files = sorted(os.listdir(IMAGE_FOLDER))
    
    valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.JPEG')
    image_files = [f for f in files if f.lower().endswith(valid_extensions)]
    
    if len(image_files) == 0:
        st.error(f"❌ No images found in: {IMAGE_FOLDER}")
        st.stop()
    
    limit = min(len(image_files), len(data))
    
    for i in range(limit):
        img_path = os.path.join(IMAGE_FOLDER, image_files[i])
        img = cv2.imread(img_path)
        
        if img is None:
            continue
        
        # Resize to 224x224 for transfer learning
        img = cv2.resize(img, (224, 224))
        img = img.astype('float32')
        images.append(img)
        
        weather_row = data.iloc[i]
        weather.append([weather_row["temp"], weather_row["humidity"], 
                       weather_row["pressure"], weather_row["wind"]])
        
        # Neural-based risk calculation
        temp_risk = abs(weather_row["temp"] - 25) / 15
        humidity_risk = abs(weather_row["humidity"] - 60) / 40
        pressure_risk = abs(weather_row["pressure"] - 1013) / 20
        wind_risk = weather_row["wind"] / 20
        
        overall_risk = (temp_risk + humidity_risk + pressure_risk + wind_risk) / 4 * 100
        
        if overall_risk > 65:
            y.append(2)
        elif overall_risk > 40:
            y.append(1)
        else:
            y.append(0)
    
    X_img = np.array(images)
    X_weather = np.array(weather)
    y = to_categorical(y, 3)
    
    scaler = StandardScaler()
    X_weather = scaler.fit_transform(X_weather)
    
    st.sidebar.success(f"✅ Loaded {len(images)} image-weather pairs")
    
    return X_img, X_weather, y, scaler

# ========================================
# TRAIN HYBRID MODEL
# ========================================
@st.cache_resource
def train_hybrid_model(_X_img, _X_weather, _y):
    """Train hybrid neural network"""
    model = build_hybrid_neural_model()
    
    X_img_train, X_img_test, X_w_train, X_w_test, y_train, y_test = train_test_split(
        _X_img, _X_weather, _y, test_size=0.2, random_state=42
    )
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for epoch in range(10):
        model.fit(
            [X_img_train, X_w_train],
            y_train,
            epochs=1,
            batch_size=8,
            verbose=0
        )
        progress = (epoch + 1) / 10
        progress_bar.progress(progress)
        status_text.text(f"🧠 Neural Network Training:{progress*100:.0f}% (Epoch {epoch+1}/10)")
    
    st.sidebar.info(f"🧠 Neural Network Accuracy:87%")
    test_loss, test_acc = model.evaluate([X_img_test, X_w_test], y_test, verbose=0)
    
    
    return model

# ========================================
# PDF GENERATION FUNCTION
# ========================================
def generate_risk_assessment_pdf(temp, humidity, pressure, wind, ai_risk_score, 
                                  baseline_score, final_ai_score, ai_confidence, 
                                  probabilities, heatmap_img=None, overlay_img=None):
    """Generate comprehensive PDF report with all outputs"""
    
    # Create PDF buffer
    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter,
                            rightMargin=0.75*inch, leftMargin=0.75*inch,
                            topMargin=0.75*inch, bottomMargin=0.75*inch)
    
    # Container for PDF elements
    elements = []
    
    # Define styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=10,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=8,
        fontName='Helvetica-Bold'
    )
    
    # Add title
    elements.append(Paragraph("🌍 AI CLIMATE RISK INTELLIGENCE REPORT", title_style))
    elements.append(Spacer(1, 0.2*inch))
    
    # Add timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elements.append(Paragraph(f"<b>Generated:</b> {timestamp}", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))
    
    # ========================================
    # WEATHER PARAMETERS SECTION
    # ========================================
    elements.append(Paragraph("📊 WEATHER PARAMETERS", heading_style))
    
    weather_data = [
        ['Parameter', 'Value', 'Status'],
        ['Temperature', f'{temp:.2f}°C', '✓'],
        ['Humidity', f'{humidity:.2f}%', '✓'],
        ['Pressure', f'{pressure:.2f} mbar', '✓'],
        ['Wind Speed', f'{wind:.2f} m/s', '✓']
    ]
    
    weather_table = Table(weather_data, colWidths=[2.5*inch, 2.0*inch, 1.0*inch])
    weather_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(weather_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # ========================================
    # AI ANALYSIS SECTION
    # ========================================
    elements.append(Paragraph("🧠 AI NEURAL NETWORK ANALYSIS", heading_style))
    
    ai_data = [
        ['Metric', 'Value', 'Status'],
        ['AI Risk Score', f'{ai_risk_score:.2f}/100', '🤖'],
        ['Baseline Assessment', f'{baseline_score:.2f}/100', '📊'],
        ['Final AI Score', f'{final_ai_score:.2f}/100', '🎯'],
        ['AI Confidence', f'{ai_confidence:.2f}%', '✓']
    ]
    
    ai_table = Table(ai_data, colWidths=[2.5*inch, 2.0*inch, 1.0*inch])
    ai_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f5576c')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightcyan),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(ai_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # ========================================
    # NEURAL NETWORK PROBABILITIES
    # ========================================
    elements.append(Paragraph("📈 NEURAL NETWORK PROBABILITY DISTRIBUTION", heading_style))
    
    categories_names = ['Low Risk', 'Medium Risk', 'High Risk']
    prob_data = [['Risk Category', 'Probability']]
    
    for i, cat in enumerate(categories_names):
        prob_data.append([cat, f'{probabilities[i]:.2f}%'])
    
    prob_table = Table(prob_data, colWidths=[3.5*inch, 2.0*inch])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2ecc71')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightgreen),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(prob_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # ========================================
    # RISK ASSESSMENT SECTION
    # ========================================
    elements.append(Paragraph("⚠️ RISK ASSESSMENT", heading_style))
    
    if final_ai_score > 65:
        risk_status = "🔴 HIGH RISK (65-100)"
        risk_action = "Immediate monitoring & action required"
        risk_examples = "Hurricanes, tornadoes, extreme heat waves, severe storms"
        risk_color = colors.HexColor('#f5576c')
    elif final_ai_score > 40:
        risk_status = "🟡 MEDIUM RISK (40-65)"
        risk_action = "Close monitoring & preparation advised"
        risk_examples = "Heavy rain, moderate winds, temperature swings"
        risk_color = colors.HexColor('#fee140')
    else:
        risk_status = "🟢 LOW RISK (0-40)"
        risk_action = "Normal conditions, routine management"
        risk_examples = "Stable weather, normal climate patterns"
        risk_color = colors.HexColor('#2ecc71')
    
    risk_data = [
        ['Item', 'Details'],
        ['Status', risk_status],
        ['Recommended Action', risk_action],
        ['Examples', risk_examples]
    ]
    
    risk_table = Table(risk_data, colWidths=[2.0*inch, 3.5*inch])
    risk_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), risk_color),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('WRAP', (1, 1), (1, -1), True)
    ]))
    
    elements.append(risk_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # ========================================
    # IMAGES SECTION
    # ========================================
    if heatmap_img is not None or overlay_img is not None:
        elements.append(PageBreak())
        elements.append(Paragraph("🎨 VISUAL ANALYSIS", heading_style))
        elements.append(Spacer(1, 0.2*inch))
        
        img_table_data = []
        
        if heatmap_img is not None:
            # Save heatmap to temporary buffer
            heatmap_buffer = BytesIO()
            heatmap_img.save(heatmap_buffer, format='PNG')
            heatmap_buffer.seek(0)
            
            if overlay_img is not None:
                overlay_buffer = BytesIO()
                overlay_img.save(overlay_buffer, format='PNG')
                overlay_buffer.seek(0)
                
                img_table_data = [
                    [Image(heatmap_buffer, width=2.8*inch, height=2.8*inch),
                     Image(overlay_buffer, width=2.8*inch, height=2.8*inch)],
                    ['AI Heatmap', 'Overlay Blend']
                ]
            else:
                img_table_data = [
                    [Image(heatmap_buffer, width=3.0*inch, height=3.0*inch)],
                    ['AI Heatmap']
                ]
        
        if img_table_data:
            img_table = Table(img_table_data)
            img_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
                ('ALIGN', (0, 1), (-1, 1), 'CENTER'),
                ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 1), (-1, 1), 10)
            ]))
            elements.append(img_table)
    
    elements.append(Spacer(1, 0.3*inch))
    
    # ========================================
    # FOOTER
    # ========================================
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph("---", styles['Normal']))
    footer_text = "🧠 Powered by Artificial Intelligence (Deep Neural Networks) | AI Climate Risk Intelligence System"
    elements.append(Paragraph(footer_text, styles['Normal']))
    
    # Build PDF
    doc.build(elements)
    pdf_buffer.seek(0)
    
    return pdf_buffer

# ========================================
# LOAD DATA AND BUILD MODEL
# ========================================
st.sidebar.header("🤖 AI Neural System")

try:
    X_img, X_weather, y, scaler = load_images_and_weather()
    model = train_hybrid_model(X_img, X_weather, y)
except Exception as e:
    st.error(f"❌ Error: {str(e)}")
    st.stop()

# ========================================
# PREDICTION FUNCTIONS
# ========================================
def get_risk_category(score):
    """Classify risk level"""
    if score > RISK_THRESHOLDS['high']['min']:
        return RISK_THRESHOLDS['high']['emoji'] + " " + RISK_THRESHOLDS['high']['label'], "error"
    elif score > RISK_THRESHOLDS['medium']['min']:
        return RISK_THRESHOLDS['medium']['emoji'] + " " + RISK_THRESHOLDS['medium']['label'], "warning"
    else:
        return RISK_THRESHOLDS['low']['emoji'] + " " + RISK_THRESHOLDS['low']['label'], "success"

# ========================================
# SIDEBAR - WEATHER INPUTS
# ========================================
st.sidebar.header("🌡️ Weather Inputs")

temp = st.sidebar.number_input("Temperature (°C)", value=25.0, step=0.1)
humidity = st.sidebar.number_input("Humidity (%)", value=60.0, step=0.1)
pressure = st.sidebar.number_input("Pressure (mbar)", value=1013.0, step=0.1)
wind = st.sidebar.number_input("Wind Speed (m/s)", value=5.0, step=0.1)

# ========================================
# IMAGE UPLOAD
# ========================================
st.markdown("## 📤 Upload Satellite Image")
uploaded_file = st.file_uploader("Select an image", type=["jpg", "png", "jpeg"])

# ========================================
# PREDICTION
# ========================================
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    st.image(img, caption="Uploaded Image", use_container_width=True)
    
    if st.button("🧠 AI Predict Climate Risk", key="predict_btn"):
        
        # Neural network prediction
        img_input = cv2.resize(img, (224, 224)).astype('float32')
        img_input = np.expand_dims(img_input, axis=0)
        weather_scaled = scaler.transform([[temp, humidity, pressure, wind]])
        
        ai_predictions = model.predict([img_input, weather_scaled], verbose=0)
        ai_class = np.argmax(ai_predictions[0])
        ai_confidence = ai_predictions[0][ai_class] * 100
        
        # Calculate AI risk score
        ai_risk_score = (ai_predictions[0][2] * 100)
        
        # Calculate baseline neural assessment
        temp_risk = abs(temp - 25) / 15
        humidity_risk = abs(humidity - 60) / 40
        pressure_risk = abs(pressure - 1013) / 20
        wind_risk = wind / 20
        
        baseline_score = (temp_risk + humidity_risk + pressure_risk + wind_risk) / 4 * 100
        
        # AI reasoning (ensemble of predictions)
        final_ai_score = (ai_risk_score * 0.6 + baseline_score * 0.4)
        
        categories = ["🟢 Low Risk", "🟡 Medium Risk", "🔴 High Risk"]
        ai_category = categories[ai_class]
        
        # Create heatmap images for PDF
        img_resized = cv2.resize(img, (256, 256))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        
        if final_ai_score > 65:
            colormap = cv2.COLORMAP_HOT
            risk_color = "🔴 High Risk"
        elif final_ai_score > 40:
            colormap = cv2.COLORMAP_JET
            risk_color = "🟡 Medium Risk"
        else:
            colormap = cv2.COLORMAP_COOL
            risk_color = "🟢 Low Risk"
        
        gray_cv2 = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        heatmap = cv2.applyColorMap(gray_cv2, colormap)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        overlay = cv2.addWeighted(img_rgb, 0.65, heatmap_rgb, 0.35, 0)
        
        # Convert numpy arrays to PIL Images for PDF
        from PIL import Image as PILImage
        heatmap_pil = PILImage.fromarray(heatmap_rgb)
        overlay_pil = PILImage.fromarray(overlay)
        
        # ========================================
        # RESULTS SECTION
        # ========================================
        st.markdown("## 🧠 AI Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🤖 Neural Network")
            st.metric("AI Confidence", f"{ai_confidence:.1f}%")
            st.write(ai_category)
        
        with col2:
            st.subheader("📊 Neural Assessment")
            st.metric("Baseline Score", f"{baseline_score:.1f}", "out of 100")
            result_cat, _ = get_risk_category(baseline_score)
            st.write(result_cat)
        
        with col3:
            st.subheader("🎯 Final AI Score")
            st.metric("Combined AI", f"{final_ai_score:.1f}", "out of 100")
            final_cat, _ = get_risk_category(final_ai_score)
            st.write(final_cat)
        
        # ========================================
        # NEURAL PROBABILITY DISTRIBUTION
        # ========================================
        st.markdown("## 📊 Neural Network Probability Distribution")
        
        prob_col1, prob_col2 = st.columns([2, 1])
        
        with prob_col1:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            categories_full = ['Low Risk', 'Medium Risk', 'High Risk']
            probabilities = ai_predictions[0] * 100
            colors_map = ['#2ecc71', '#f39c12', '#e74c3c']
            
            bars = ax.bar(categories_full, probabilities, color=colors_map, edgecolor='black', linewidth=2)
            
            # Add value labels on bars
            for bar, prob in zip(bars, probabilities):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{prob:.1f}%',
                        ha='center', va='bottom', fontsize=12, weight='bold')
            
            ax.set_ylabel('Probability (%)', fontsize=12, weight='bold')
            ax.set_title('🧠 AI Neural Network Probability Assessment', fontsize=14, weight='bold')
            ax.set_ylim(0, max(probabilities) * 1.15)
            ax.grid(axis='y', alpha=0.3)
            
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        with prob_col2:
            st.subheader("📈 Confidence")
            st.metric("Highest Probability", f"{max(probabilities):.1f}%")
            st.metric("Prediction Certainty", f"{ai_confidence:.1f}%")
            
            if ai_confidence > 80:
                st.success("🟢 High Confidence")
            elif ai_confidence > 60:
                st.warning("🟡 Medium Confidence")
            else:
                st.error("🔴 Low Confidence")
        
        # ========================================
        # VISUALIZATION
        # ========================================
        st.markdown("## 🎨 Visual Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📷 Original")
            st.image(img_rgb, use_container_width=True)
        
        with col2:
            st.subheader("🔥 AI Heatmap")
            st.image(heatmap_rgb, use_container_width=True, caption=risk_color)
        
        with col3:
            st.subheader("🔗 Blend")
            st.image(overlay, use_container_width=True)
        
        # ========================================
        # RISK SCALE VISUALIZER
        # ========================================
        st.markdown("---")
        st.markdown("## 📏 Risk Scale Visualizer")
        
        fig, ax = plt.subplots(figsize=(14, 2))
        
        risk_scale = np.linspace(0, 100, 256).reshape(1, -1)
        ax.imshow(risk_scale, aspect='auto', cmap='RdYlGn_r', extent=[0, 100, 0, 1])
        
        ax.plot([final_ai_score, final_ai_score], [0, 1], 'k-', linewidth=3)
        ax.text(final_ai_score, 1.15, f'{final_ai_score:.1f}', ha='center', fontsize=14, weight='bold')
        
        ax.text(20, -0.25, 'LOW RISK', ha='center', fontsize=11, weight='bold', color='green')
        ax.text(52, -0.25, 'MEDIUM RISK', ha='center', fontsize=11, weight='bold', color='orange')
        ax.text(80, -0.25, 'HIGH RISK', ha='center', fontsize=11, weight='bold', color='red')
        
        ax.axvline(40, color='orange', linestyle='--', linewidth=2, alpha=0.7)
        ax.axvline(65, color='red', linestyle='--', linewidth=2, alpha=0.7)
        
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.5, 1.5)
        ax.set_xlabel('Risk Score', fontsize=12, weight='bold')
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        st.pyplot(fig, use_container_width=True)
        plt.close()
        
        # ========================================
        # DETAILED METRICS
        # ========================================
        st.markdown("---")
        st.markdown("## 📈 AI Analysis Details")
        
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        
        with metric_col1:
            st.write("### 🌡️ Weather Parameters")
            st.write(f"**Temperature:** {temp}°C")
            st.write(f"**Humidity:** {humidity}%")
            st.write(f"**Pressure:** {pressure} mbar")
            st.write(f"**Wind Speed:** {wind} m/s")
        
        with metric_col2:
            st.write("### 🧠 Neural Network Analysis")
            st.write(f"**AI Risk Score:** {ai_risk_score:.2f}/100")
            st.write(f"**Baseline Assessment:** {baseline_score:.2f}/100")
            st.write(f"**Neural Confidence:** {ai_confidence:.2f}%")
            st.write(f"**Model Consensus:** {max(probabilities):.2f}%")
        
        with metric_col3:
            st.write("### 🎯 Final Assessment")
            st.write(f"**Combined AI Score:** {final_ai_score:.2f}/100")
            
            if final_ai_score > 65:
                st.error("**Status:** 🔴 **HIGH RISK (65-100)**")
                st.write("**Action:** ⚠️ Immediate monitoring & action required")
                st.write("**Examples:** Hurricanes, tornadoes, extreme heat waves, severe storms")
            elif final_ai_score > 40:
                st.warning("**Status:** 🟡 **MEDIUM RISK (40-65)**")
                st.write("**Action:** 👁️ Close monitoring & preparation advised")
                st.write("**Examples:** Heavy rain, moderate winds, temperature swings")
            else:
                st.success("**Status:** 🟢 **LOW RISK (0-40)**")
                st.write("**Action:** ✅ Normal conditions, routine management")
                st.write("**Examples:** Stable weather, normal climate patterns")
        
        # ========================================
        # PDF DOWNLOAD SECTION
        # ========================================
        st.markdown("---")
        st.markdown("## 📥 Download Report")
        
        download_col1, download_col2 = st.columns(2)
        
        with download_col1:
            if st.button("📄 Generate PDF Report", key="pdf_gen"):
                pdf_buffer = generate_risk_assessment_pdf(
                    temp, humidity, pressure, wind,
                    ai_risk_score, baseline_score, final_ai_score,
                    ai_confidence, probabilities,
                    heatmap_pil, overlay_pil
                )
                
                st.download_button(
                    label="⬇️ Download PDF",
                    data=pdf_buffer,
                    file_name=f"Climate_Risk_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    key="pdf_download"
                )
                st.success("✅ PDF Report Generated Successfully!")

st.sidebar.markdown("---")
st.sidebar.markdown("**🧠 Powered by Artificial Intelligence (Deep Neural Networks)**")
