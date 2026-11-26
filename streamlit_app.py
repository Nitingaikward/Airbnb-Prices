"""
NYC Airbnb Price Prediction - Modern Streamlit Web Application
==============================================================
Author: Senior Full Stack Machine Learning Developer
Design: Airbnb-Inspired Modern Web Dashboard
"""

import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import joblib

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & AIRBNB-INSPIRED THEME
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NYC Airbnb Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Airbnb styling CSS
st.markdown("""
<style>
    /* Primary Airbnb Colors */
    :root {
        --airbnb-rausch: #FF5A5F;
        --airbnb-babu: #00A699;
        --airbnb-arches: #FC642D;
        --airbnb-hof: #484848;
        --airbnb-foggy: #767676;
    }
    .main-header {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        color: #484848;
        padding-bottom: 5px;
    }
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f9f9f9 100%);
        border: 1px solid #eaeaea;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        text-align: center;
        margin-bottom: 15px;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #FF5A5F;
        margin: 5px 0;
    }
    .metric-label {
        font-size: 0.95rem;
        color: #767676;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
    .stButton>button {
        background-color: #FF5A5F !important;
        color: white !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        border: none !important;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #e0484d !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(255, 90, 95, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. SESSION STATE MANAGEMENT (PREDICTION HISTORY & PRESETS)
# -----------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state["history"] = []

# Sample listing presets
PRESETS = {
    "Midtown Manhattan High-Rise": {
        "neighbourhood_group": "Manhattan",
        "room_type": "Entire home/apt",
        "latitude": 40.7580,
        "longitude": -73.9855,
        "minimum_nights": 2,
        "number_of_reviews": 45,
        "reviews_per_month": 2.1,
        "calculated_host_listings_count": 2,
        "availability_365": 220,
    },
    "Williamsburg Brooklyn Brownstone": {
        "neighbourhood_group": "Brooklyn",
        "room_type": "Entire home/apt",
        "latitude": 40.7144,
        "longitude": -73.9553,
        "minimum_nights": 3,
        "number_of_reviews": 88,
        "reviews_per_month": 3.4,
        "calculated_host_listings_count": 1,
        "availability_365": 140,
    },
    "Astoria Queens Private Bedroom": {
        "neighbourhood_group": "Queens",
        "room_type": "Private room",
        "latitude": 40.7644,
        "longitude": -73.9235,
        "minimum_nights": 1,
        "number_of_reviews": 18,
        "reviews_per_month": 1.2,
        "calculated_host_listings_count": 1,
        "availability_365": 300,
    },
    "Bronx Budget Shared Room": {
        "neighbourhood_group": "Bronx",
        "room_type": "Shared room",
        "latitude": 40.8448,
        "longitude": -73.8648,
        "minimum_nights": 1,
        "number_of_reviews": 5,
        "reviews_per_month": 0.5,
        "calculated_host_listings_count": 1,
        "availability_365": 365,
    },
}

BOROUGH_CENTROIDS = {
    "Manhattan": (40.7831, -73.9712),
    "Brooklyn": (40.6782, -73.9442),
    "Queens": (40.7282, -73.7949),
    "Bronx": (40.8448, -73.8648),
    "Staten Island": (40.5795, -74.1502),
}

# -----------------------------------------------------------------------------
# 3. MODEL INGESTION & ERROR HANDLING
# -----------------------------------------------------------------------------
@st.cache_resource
def load_trained_pipeline():
    """
    Load serialized end-to-end Scikit-Learn Pipeline from models/.
    """
    candidate_paths = [
        os.path.join("models", "linear_regression.pkl"),
        os.path.join("..", "models", "linear_regression.pkl"),
        os.path.join("NYC-Airbnb-Price-Prediction", "models", "linear_regression.pkl"),
    ]
    resolved_path = None
    for p in candidate_paths:
        if os.path.exists(p):
            resolved_path = p
            break

    if not resolved_path:
        return None, candidate_paths

    try:
        pipeline = joblib.load(resolved_path)
        return pipeline, resolved_path
    except Exception as e:
        return None, str(e)

pipeline, model_info = load_trained_pipeline()

# -----------------------------------------------------------------------------
# 4. SIDEBAR - PARAMETER SELECTION & PRESETS
# -----------------------------------------------------------------------------
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/6/69/Airbnb_Logo_B%C3%A9lo.svg", width=140)
st.sidebar.markdown("### 🎛️ **Listing Specifications**")

# Preset selector
selected_preset = st.sidebar.selectbox(
    "💡 Quick Sample Preset:",
    ["-- Custom Input --"] + list(PRESETS.keys()),
    index=0
)

# Populate defaults from preset if selected
if selected_preset != "-- Custom Input --":
    p_data = PRESETS[selected_preset]
    def_borough = p_data["neighbourhood_group"]
    def_room = p_data["room_type"]
    def_lat = p_data["latitude"]
    def_lon = p_data["longitude"]
    def_min_nights = p_data["minimum_nights"]
    def_reviews = p_data["number_of_reviews"]
    def_rpm = p_data["reviews_per_month"]
    def_hosts = p_data["calculated_host_listings_count"]
    def_avail = p_data["availability_365"]
else:
    def_borough = "Manhattan"
    def_room = "Entire home/apt"
    def_lat, def_lon = BOROUGH_CENTROIDS[def_borough]
    def_min_nights = 2
    def_reviews = 25
    def_rpm = 1.5
    def_hosts = 1
    def_avail = 180

# 1. Geographic Borough
borough = st.sidebar.selectbox(
    "Neighbourhood Group (Borough)",
    list(BOROUGH_CENTROIDS.keys()),
    index=list(BOROUGH_CENTROIDS.keys()).index(def_borough)
)

# Auto-update coordinates when borough changes in custom mode
if selected_preset == "-- Custom Input --":
    auto_lat, auto_lon = BOROUGH_CENTROIDS[borough]
else:
    auto_lat, auto_lon = def_lat, def_lon

# 2. Room Type
room_type = st.sidebar.selectbox(
    "Room Type",
    ["Entire home/apt", "Private room", "Shared room"],
    index=["Entire home/apt", "Private room", "Shared room"].index(def_room)
)

# 3. GPS Coordinates
col_lat, col_lon = st.sidebar.columns(2)
latitude = col_lat.number_input("Latitude", min_value=40.40, max_value=41.10, value=auto_lat, format="%.5f")
longitude = col_lon.number_input("Longitude", min_value=-74.40, max_value=-73.60, value=auto_lon, format="%.5f")

# 4. Stay Requirements & Popularity
minimum_nights = st.sidebar.slider("Minimum Nights Required", min_value=1, max_value=364, value=def_min_nights)
availability_365 = st.sidebar.slider("Annual Calendar Availability (Days)", min_value=0, max_value=365, value=def_avail)

col_rev1, col_rev2 = st.sidebar.columns(2)
number_of_reviews = col_rev1.number_input("Total Reviews Count", min_value=0, max_value=800, value=def_reviews)
reviews_per_month = col_rev2.number_input("Monthly Review Velocity", min_value=0.0, max_value=30.0, value=def_rpm, step=0.1)

host_listings_count = st.sidebar.number_input("Host Total Listings Count", min_value=1, max_value=350, value=def_hosts)

st.sidebar.markdown("---")
reset_btn = st.sidebar.button("🔄 Reset Inputs")
if reset_btn:
    st.session_state["history"] = []
    st.rerun()

# -----------------------------------------------------------------------------
# 5. MAIN DASHBOARD CONTENT
# -----------------------------------------------------------------------------
st.title("🗽 New York City Airbnb Price Predictor")
st.markdown(
    "Predict fair market nightly rates across New York City using our trained "
    "**Multiple Linear Regression Pipeline** with automated preprocessing and spatial feature scaling."
)

if pipeline is None:
    st.error(
        f"⚠️ **Trained Model Artifact Missing!**\n\n"
        f"The application could not find `models/linear_regression.pkl`.\n"
        f"Please run the training pipeline first: `python src/train_model.py`.\n"
        f"Search locations: `{model_info}`"
    )
    st.stop()

# Interactive Tabs
tab_pred, tab_geo, tab_perf, tab_method, tab_about = st.tabs([
    "🏷️ Price Estimation",
    "🗺️ Spatial Map Preview",
    "📈 Model Evaluation & Analytics",
    "📐 Statistical Methodology",
    "ℹ️ About Project"
])

# -----------------------------------------------------------------------------
# TAB 1: PRICE ESTIMATION
# -----------------------------------------------------------------------------
with tab_pred:
    col_cta1, col_cta2 = st.columns([1, 3])
    with col_cta1:
        predict_trigger = st.button("🚀 Calculate Estimated Price", type="primary", use_container_width=True)

    # Input payload
    input_payload = {
        "neighbourhood_group": borough,
        "latitude": latitude,
        "longitude": longitude,
        "room_type": room_type,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "reviews_per_month": reviews_per_month,
        "calculated_host_listings_count": host_listings_count,
        "availability_365": availability_365,
    }

    if predict_trigger:
        input_df = pd.DataFrame([input_payload])
        try:
            # Model inference
            raw_prediction = float(pipeline.predict(input_df)[0])
            final_price = float(np.round(np.maximum(10.0, raw_prediction), 2))

            # Store in session history
            st.session_state["history"].append({
                "Borough": borough,
                "Room Type": room_type,
                "Min Nights": minimum_nights,
                "Availability": availability_365,
                "Estimated Nightly": f"${final_price:.2f}"
            })

            st.success("✅ **Price Estimation Computed Successfully!**")

            # Metric Scorecards
            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Estimated Nightly Price</div>
                    <div class="metric-value">${final_price:.2f}</div>
                    <small style="color:#767676;">USD / night</small>
                </div>
                """, unsafe_allow_html=True)

            with m_col2:
                stay_3n = final_price * 3
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Estimated 3-Night Stay</div>
                    <div class="metric-value">${stay_3n:.2f}</div>
                    <small style="color:#767676;">Ideal weekend getaway</small>
                </div>
                """, unsafe_allow_html=True)

            with m_col3:
                stay_7n = final_price * 7 * 0.95
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Estimated 7-Night Stay</div>
                    <div class="metric-value">${stay_7n:.2f}</div>
                    <small style="color:#00A699; font-weight:600;">Includes 5% weekly discount</small>
                </div>
                """, unsafe_allow_html=True)

            # Prediction Explanation
            st.markdown("### 🔍 **Prediction Explanation & Value Drivers**")
            exp_col1, exp_col2 = st.columns(2)

            with exp_col1:
                st.markdown(f"""
                - **Borough Premium**: Located in **{borough}**.
                  - *Manhattan* commands the highest macro-geographic premium (+~$22/night baseline).
                  - *Brooklyn* offers high demand with competitive pricing.
                - **Room Type Impact**: Selected **{room_type}**.
                  - *Entire home/apt* serves as the premium benchmark.
                  - *Private room* incurs an average **-$78.95/night** discount.
                  - *Shared room* incurs an average **-$103.94/night** discount.
                """)

            with exp_col2:
                # Comparison with empirical borough median
                borough_medians = {"Manhattan": 140, "Brooklyn": 90, "Queens": 75, "Bronx": 65, "Staten Island": 75}
                median_b = borough_medians.get(borough, 100)
                diff = final_price - median_b
                sign = "+" if diff > 0 else ""
                st.markdown(f"""
                - **Borough Median Comparison**:
                  - Typical {borough} median listing rate: **${median_b:.2f}**.
                  - Your estimated listing is **{sign}${diff:.2f}** relative to borough median.
                - **Confidence Interval**:
                  - Model Test MAE is **$38.14**.
                  - Expected market bracket: **${max(10.0, final_price - 38.14):.2f} – ${final_price + 38.14:.2f}**.
                """)

        except Exception as err:
            st.error(f"Inference Failure: {err}")

    # Session History Table
    if st.session_state["history"]:
        st.markdown("---")
        st.subheader("📜 Current Session Prediction History")
        history_df = pd.DataFrame(st.session_state["history"])
        st.dataframe(history_df, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 2: SPATIAL MAP PREVIEW
# -----------------------------------------------------------------------------
with tab_geo:
    st.subheader(f"📍 Geographic Location Map ({borough})")
    st.write(f"Displaying coordinates: **Latitude {latitude:.5f}, Longitude {longitude:.5f}**")
    map_df = pd.DataFrame({"lat": [latitude], "lon": [longitude]})
    st.map(map_df, zoom=12)

# -----------------------------------------------------------------------------
# TAB 3: MODEL EVALUATION & ANALYTICS
# -----------------------------------------------------------------------------
with tab_perf:
    st.subheader("📊 Model Performance on Held-Out Test Set (N = 9,282)")

    perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
    perf_col1.metric("R² Score", "0.4699", "47.0% variance explained")
    perf_col2.metric("Mean Absolute Error (MAE)", "$38.14", "33.5% lower than baseline")
    perf_col3.metric("Root Mean Squared Error (RMSE)", "$52.13", "Residual spread")
    perf_col4.metric("Median Absolute Error", "$28.34", "50% of errors < $28.34")

    st.markdown("---")
    st.subheader("📈 Diagnostic Figures")

    img_col1, img_col2 = st.columns(2)
    diag_path1 = os.path.join("reports", "model_evaluation.png")
    if not os.path.exists(diag_path1):
        diag_path1 = os.path.join("NYC-Airbnb-Price-Prediction", "reports", "model_evaluation.png")

    diag_path2 = os.path.join("reports", "residual_analysis.png")
    if not os.path.exists(diag_path2):
        diag_path2 = os.path.join("NYC-Airbnb-Price-Prediction", "reports", "residual_analysis.png")

    if os.path.exists(diag_path1):
        with img_col1:
            st.image(diag_path1, caption="Figure 1: Model Diagnostics & Error Benchmark", use_container_width=True)

    if os.path.exists(diag_path2):
        with img_col2:
            st.image(diag_path2, caption="Figure 2: Residual Analysis by Price Tier", use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: STATISTICAL METHODOLOGY
# -----------------------------------------------------------------------------
with tab_method:
    st.subheader("📐 Statistical Methodology: Multiple Linear Regression")
    st.markdown(r"""
    ### 1. Ordinary Least Squares Formulation
    The model estimates nightly price $\hat{y}$ by minimizing the Sum of Squared Residuals:
    $$\min_{\beta} \sum_{i=1}^{n} \left( y_i - \mathbf{x}_i^T \beta \right)^2$$
    
    ### 2. Preprocessing & Encoding Protocol
    - **One-Hot Encoding with `drop_first=True`**:
      Categorical features (`neighbourhood_group`, `room_type`) are encoded into $k-1$ binary columns. This eliminates the **Dummy Variable Trap** (perfect multicollinearity) and ensures the Gram matrix $(\\mathbf{X}^T \\mathbf{X})$ is invertible.
    - **StandardScaler**:
      All continuous and discrete numerical features are scaled to zero mean and unit variance $(\\mu = 0, \\sigma = 1)$ solely using training partition statistics to prevent data leakage.
    - **Outlier Mitigation**:
      Prices were trimmed at the 95th percentile ($355.00) and minimum nights capped at $< 365$, removing high-leverage points that otherwise distort OLS hyperplanes.
    """)

# -----------------------------------------------------------------------------
# TAB 5: ABOUT PROJECT
# -----------------------------------------------------------------------------
with tab_about:
    st.subheader("ℹ️ About the NYC Airbnb Price Prediction Project")
    st.markdown("""
    - **Academic Objective**: Build a robust, reproducible, and explainable Machine Learning pipeline to predict short-term rental prices across New York City.
    - **Data Source**: Official Kaggle New York City Airbnb Open Data (2019).
    - **Architecture**: Modular Python package (`src/`) + Jupyter Research (`notebooks/`) + Streamlit Frontend (`app/`).
    - **Tech Stack**: Python 3.14, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Streamlit, Joblib.
    """)
