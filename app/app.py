import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Crop Recommendation System",
    page_icon="🌱",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(
        135deg,
        #EDF4E8 0%,
        #F8F8EF 50%,
        #E4EFE2 100%
    );
}

/* Main content width */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Global text visibility */
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stMarkdown,
.stMarkdown p,
.stMarkdown li,
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #294B32 !important;
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: #245438 !important;
    font-weight: 750 !important;
}

/* Main title */
.main-title {
    text-align: center;
    color: #1F5132 !important;
    font-size: 39px;
    font-weight: 800;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #58765D !important;
    font-size: 17px;
    margin-bottom: 25px;
}

/* Hero banner */
.hero {
    background: linear-gradient(
        120deg,
        #245B39,
        #4D8752
    );
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 5px 18px rgba(30, 80, 40, 0.13);
}

.hero h2 {
    color: #FFFFFF !important;
    font-size: 27px;
    margin-bottom: 10px;
}

.hero p {
    color: #F1F8ED !important;
    font-size: 16px;
}

/* Section title */
.section-title {
    color: #245438 !important;
    font-size: 23px;
    font-weight: 750;
    margin-bottom: 12px;
}

/* Input labels */
div[data-testid="stWidgetLabel"] p,
div[data-testid="stWidgetLabel"] label,
.stNumberInput label {
    color: #294B32 !important;
    font-weight: 650 !important;
}

/* Input fields */
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #263D2C !important;
    -webkit-text-fill-color: #263D2C !important;
    border: 1px solid #B8CDB5 !important;
    border-radius: 9px !important;
}

/* Input field buttons */
.stNumberInput button {
    background-color: #E8F1E4 !important;
    color: #245438 !important;
}

/* Input focus */
.stNumberInput input:focus {
    border-color: #4D8752 !important;
    box-shadow: 0 0 0 1px #4D8752 !important;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D0DFC9 !important;
    border-radius: 14px !important;
    padding: 12px !important;
}

/* Card captions */
[data-testid="stCaptionContainer"] p {
    color: #647B66 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #347A45,
        #5C9854
    ) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    height: 48px;
    font-size: 16px !important;
    font-weight: 700 !important;
}

/* Button text */
.stButton > button p,
.stButton > button span {
    color: #FFFFFF !important;
}

/* Button hover */
.stButton > button:hover {
    background: #245E36 !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* Result card */
.result-card {
    background: linear-gradient(
        120deg,
        #DDEED6,
        #F3F8EC
    );
    border: 2px solid #8BB77A;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin-top: 25px;
    box-shadow: 0 5px 15px rgba(45, 100, 50, 0.10);
}

.result-card h3 {
    color: #397044 !important;
    font-size: 22px;
}

.result-card h1 {
    color: #205B32 !important;
    font-size: 42px;
    margin: 12px 0;
}

.result-card p {
    color: #496A4D !important;
    font-size: 15px;
}

/* Information cards */
.info-card {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 13px;
    border: 1px solid #D3E1CC;
    border-top: 5px solid #609653;
    min-height: 145px;
}

.info-card h4 {
    color: #285638 !important;
}

.info-card p {
    color: #5C735F !important;
    font-size: 14px;
}

/* Success messages */
div[data-testid="stAlert"] {
    color: #245438 !important;
}

/* Progress bar */
div[data-testid="stProgressBar"] > div {
    background-color: #D5E4D0 !important;
}

div[data-testid="stProgressBar"] > div > div {
    background-color: #4D8752 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #58765D !important;
    font-size: 14px;
    padding-top: 25px;
}

.footer p {
    color: #58765D !important;
}

/* Divider */
hr {
    border-color: #CADBC4 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_path = Path(__file__).parent / "crop_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            "crop_model.pkl is missing. "
            "Keep it in the same folder as app.py."
        )

    return joblib.load(model_path)


try:
    model = load_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ==========================================
# 4. DEFAULT INPUT VALUES
# ==========================================

defaults = {
    "N": 90.0,
    "P": 42.0,
    "K": 43.0,
    "ph": 6.5,
    "temperature": 20.8,
    "humidity": 82.0,
    "rainfall": 202.0
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "confidence" not in st.session_state:
    st.session_state.confidence = None


# ==========================================
# 5. RESET FUNCTION
# ==========================================

def reset_values():

    for key, value in defaults.items():
        st.session_state[key] = value

    st.session_state.prediction = None
    st.session_state.confidence = None


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    '🌱 Smart Crop Recommendation System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An intelligent machine learning solution for agriculture'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="hero">
    <h2>🌾 Grow Smarter, Choose Better!</h2>
    <p>
        Discover the most suitable crop using soil nutrients
        and environmental conditions.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. INPUT DETAILS
# ==========================================

st.markdown(
    '<div class="section-title">'
    '🧪 Enter Agricultural Details'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter your soil and weather measurements below."
)


# ==========================================
# 8. SOIL INFORMATION
# ==========================================

soil_col, weather_col = st.columns(2, gap="large")

with soil_col:

    with st.container(border=True):

        st.subheader("🌿 Soil Information")

        st.caption("Provide the soil nutrient measurements.")

        N = st.number_input(
            "Nitrogen (N)",
            min_value=0.0,
            max_value=140.0,
            step=1.0,
            key="N"
        )

        P = st.number_input(
            "Phosphorus (P)",
            min_value=0.0,
            max_value=145.0,
            step=1.0,
            key="P"
        )

        K = st.number_input(
            "Potassium (K)",
            min_value=0.0,
            max_value=205.0,
            step=1.0,
            key="K"
        )

        ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            step=0.1,
            key="ph"
        )


# ==========================================
# 9. WEATHER INFORMATION
# ==========================================

with weather_col:

    with st.container(border=True):

        st.subheader("☀️ Weather Information")

        st.caption("Provide the environmental measurements.")

        temperature = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            max_value=50.0,
            step=0.1,
            key="temperature"
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key="humidity"
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=300.0,
            step=1.0,
            key="rainfall"
        )


# ==========================================
# 10. ACTION BUTTONS
# ==========================================

st.write("")

button1, button2 = st.columns(2)

with button1:

    predict_button = st.button(
        "🌱 Recommend Best Crop",
        use_container_width=True
    )

with button2:

    st.button(
        "🔄 Reset Values",
        on_click=reset_values,
        use_container_width=True
    )


# ==========================================
# 11. CROP PREDICTION
# ==========================================

if predict_button:

    input_data = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=[
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ]
    )

    try:

        prediction = model.predict(input_data)[0]

        st.session_state.prediction = str(prediction)

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            st.session_state.confidence = float(
                max(probabilities) * 100
            )

        else:

            st.session_state.confidence = None

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ==========================================
# 12. DISPLAY RESULT
# ==========================================

if st.session_state.prediction is not None:

    crop = st.session_state.prediction

    st.markdown(f"""
    <div class="result-card">
        <h3>🌾 Your Recommended Crop</h3>
        <h1>🌱 {crop.title()}</h1>
        <p>
            Based on the entered soil and weather conditions,
            this is the crop recommended by your trained model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    confidence = st.session_state.confidence

    if confidence is not None:

        st.write("")

        st.subheader("📊 Prediction Confidence")

        st.progress(confidence / 100)

        st.write(
            f"Estimated model confidence: **{confidence:.2f}%**"
        )

    st.success("Crop recommendation generated successfully!")


# ==========================================
# 13. ABOUT THE PROJECT
# ==========================================

st.write("")
st.divider()

st.markdown(
    '<div class="section-title">🌍 About This Project</div>',
    unsafe_allow_html=True
)

info1, info2, info3 = st.columns(3)

with info1:

    st.markdown("""
    <div class="info-card">
        <h4>🌱 Soil Analysis</h4>
        <p>
            Analyzes Nitrogen, Phosphorus, Potassium
            and soil pH values.
        </p>
    </div>
    """, unsafe_allow_html=True)

with info2:

    st.markdown("""
    <div class="info-card">
        <h4>🌦️ Weather Analysis</h4>
        <p>
            Considers temperature, humidity
            and rainfall conditions.
        </p>
    </div>
    """, unsafe_allow_html=True)

with info3:

    st.markdown("""
    <div class="info-card">
        <h4>🤖 Machine Learning</h4>
        <p>
            Uses a trained Random Forest classifier
            to recommend a suitable crop.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 14. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <hr>
    <h4>🌿 Smart Crop Recommendation System</h4>
    <p>Developed using Python | Streamlit | Random Forest</p>
    <p>Technology for Smarter Agriculture</p>
</div>
""", unsafe_allow_html=True)
