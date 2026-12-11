from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

# =========================
# PAGE CONFIGURATION
# =========================

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "hotel_cancellation_pipeline.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(
    page_title="Hotel Booking Predictor",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

header {
    background-color: transparent !important;
}

.hero {
    background: linear-gradient(120deg, #172554, #1e3a8a, #164e63);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #334155;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 10px;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

.stat-card {
    background: #172033;
    border: 1px solid #263449;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    min-height: 120px;
}

.stat-title {
    color: #94a3b8;
    font-size: 14px;
}

.stat-value {
    color: #38bdf8;
    font-size: 28px;
    font-weight: bold;
    margin-top: 8px;
}

.section-title {
    color: #38bdf8;
    font-size: 22px;
    font-weight: bold;
    margin-top: 15px;
    margin-bottom: 15px;
}

.result-card {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 18px;
    padding: 28px;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    color: #94a3b8;
    font-size: 15px;
}

.result-value {
    color: #38bdf8;
    font-size: 48px;
    font-weight: bold;
    margin: 10px 0;
}

.result-status {
    font-size: 24px;
    font-weight: bold;
    margin-top: 10px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #0891b2);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
    transition: 0.3s;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0e7490);
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #172033;
    border: 1px solid #263449;
    padding: 15px;
    border-radius: 12px;
}

label {
    color: #cbd5e1 !important;
}

hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)


# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_artifacts():

    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)

    metadata = json.loads(
        META_PATH.read_text(encoding="utf-8")
    )

    return model, metadata


pipeline, metadata = load_artifacts()

if pipeline is None:
    st.error(
        "Model files are missing. "
        "Run python final_model.py from the project root first."
    )
    st.stop()


# =========================
# HEADER
# =========================

st.markdown("""
<div class="hero">
    <h1>🏨 Hotel Booking Cancellation Predictor</h1>
    <p>
        AI-Powered Hotel Reservation Analytics<br>
        Predict booking cancellations using Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================
# MODEL PERFORMANCE
# =========================

st.markdown(
    '<div class="section-title">📊 Model Performance</div>',
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("Test Accuracy", "84.57%")

with m2:
    st.metric("Precision", "69.47%")

with m3:
    st.metric("Recall", "77.57%")

with m4:
    st.metric("ROC-AUC", "91.57%")

st.caption(
    "Performance metrics are based on the final test-set evaluation."
)

st.divider()


# =========================
# BOOKING FORM
# =========================

st.markdown(
    '<div class="section-title">📝 Booking Information</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the reservation details below to predict its cancellation probability."
)

with st.form("booking_form"):

    # BOOKING DETAILS

    st.subheader("🏨 Booking Details")

    c1, c2, c3 = st.columns(3)

    with c1:

        hotel = st.selectbox(
            "Hotel",
            ["Resort Hotel", "City Hotel"]
        )

        lead_time = st.number_input(
            "Lead time (days)",
            min_value=0,
            max_value=2000,
            value=30
        )

        arrival_year = st.selectbox(
            "Arrival year",
            [2015, 2016, 2017]
        )

        arrival_month = st.selectbox(
            "Arrival month",
            [
                "January", "February", "March",
                "April", "May", "June",
                "July", "August", "September",
                "October", "November", "December"
            ],
            index=6
        )

    with c2:

        arrival_week = st.number_input(
            "Arrival week number",
            min_value=1,
            max_value=53,
            value=27
        )

        arrival_day = st.number_input(
            "Arrival day",
            min_value=1,
            max_value=31,
            value=15
        )

        weekend_nights = st.number_input(
            "Weekend nights",
            min_value=0,
            max_value=30,
            value=1
        )

        week_nights = st.number_input(
            "Week nights",
            min_value=0,
            max_value=60,
            value=2
        )

    with c3:

        meal = st.selectbox(
            "Meal",
            ["BB", "HB", "FB", "SC", "Undefined"]
        )

        country = st.text_input(
            "Country code",
            value="PRT",
            help="Use a 3-letter country code."
        )

        market_segment = st.selectbox(
            "Market segment",
            [
                "Online TA", "Offline TA/TO",
                "Groups", "Direct", "Corporate",
                "Complementary", "Aviation", "Undefined"
            ]
        )

        distribution_channel = st.selectbox(
            "Distribution channel",
            ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
        )

    st.divider()

    # GUEST INFORMATION

    st.subheader("👥 Guest Information")

    g1, g2, g3 = st.columns(3)

    with g1:

        adults = st.number_input(
            "Adults",
            min_value=0,
            max_value=20,
            value=2
        )

        children = st.number_input(
            "Children",
            min_value=0,
            max_value=10,
            value=0
        )

        babies = st.number_input(
            "Babies",
            min_value=0,
            max_value=10,
            value=0
        )

    with g2:

        repeated_guest = st.selectbox(
            "Repeated guest?",
            [0, 1],
            format_func=lambda x: "Yes" if x else "No"
        )

        previous_cancellations = st.number_input(
            "Previous cancellations",
            min_value=0,
            max_value=100,
            value=0
        )

        previous_bookings = st.number_input(
            "Previous bookings not canceled",
            min_value=0,
            max_value=500,
            value=0
        )

    with g3:

        customer_type = st.selectbox(
            "Customer type",
            [
                "Transient",
                "Transient-Party",
                "Contract",
                "Group"
            ]
        )

        agent = st.text_input(
            "Agent ID (0 if none)",
            value="0"
        )

        waiting_list = st.number_input(
            "Days in waiting list",
            min_value=0,
            max_value=365,
            value=0
        )

    st.divider()

    # ADDITIONAL INFORMATION

    st.subheader("💳 Additional Booking Information")

    a1, a2, a3 = st.columns(3)

    with a1:

        reserved_room = st.selectbox(
            "Reserved room type",
            list("ABCDEFGHIL")
        )

        booking_changes = st.number_input(
            "Booking changes",
            min_value=0,
            max_value=100,
            value=0
        )

    with a2:

        deposit_type = st.selectbox(
            "Deposit type",
            ["No Deposit", "Non Refund", "Refundable"]
        )

        adr = st.number_input(
            "Average daily rate (ADR)",
            min_value=0.0,
            max_value=5000.0,
            value=100.0,
            step=5.0
        )

    with a3:

        parking = st.number_input(
            "Required car parking spaces",
            min_value=0,
            max_value=10,
            value=0
        )

        special_requests = st.number_input(
            "Total special requests",
            min_value=0,
            max_value=10,
            value=0
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Cancellation"
    )


# =========================
# PREDICTION
# =========================

if submitted:

    if adults + children + babies == 0:

        st.warning("Please enter at least one guest.")

    else:

        row = {

            "hotel": hotel,
            "lead_time": lead_time,
            "arrival_date_year": arrival_year,
            "arrival_date_month": arrival_month,
            "arrival_date_week_number": arrival_week,
            "arrival_date_day_of_month": arrival_day,
            "stays_in_weekend_nights": weekend_nights,
            "stays_in_week_nights": week_nights,
            "adults": adults,
            "children": children,
            "babies": babies,
            "meal": meal,
            "country": country.strip().upper() or "Unknown",
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "is_repeated_guest": repeated_guest,
            "previous_cancellations": previous_cancellations,
            "previous_bookings_not_canceled": previous_bookings,
            "reserved_room_type": reserved_room,
            "booking_changes": booking_changes,
            "deposit_type": deposit_type,
            "agent": str(agent).strip() or "0",
            "days_in_waiting_list": waiting_list,
            "customer_type": customer_type,
            "adr": adr,
            "required_car_parking_spaces": parking,
            "total_of_special_requests": special_requests,

        }

        # FEATURE ENGINEERING

        row["total_guests"] = adults + children + babies

        row["total_nights"] = weekend_nights + week_nights

        row["is_weekend_stay"] = int(weekend_nights > 0)

        row["has_previous_cancellations"] = int(
            previous_cancellations > 0
        )

        input_df = pd.DataFrame([row])

        # MODEL PREDICTION

        try:

            probability = float(
                pipeline.predict_proba(input_df)[0, 1]
            )

            threshold = float(metadata["threshold"])

            canceled = probability >= threshold

            # RESULT SECTION

            st.divider()

            st.markdown(
                '<div class="section-title">🎯 Prediction Results</div>',
                unsafe_allow_html=True
            )

            r1, r2 = st.columns([2, 1])

            with r1:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.markdown(
                    '<div class="result-label">'
                    'Cancellation Probability'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-value">'
                    f'{probability:.1%}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                if canceled:

                    st.markdown(
                        '<div class="result-status" '
                        'style="color:#f87171;">'
                        '⚠️ Canceled'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    st.write(
                        "The model predicts that this booking "
                        "is likely to be canceled."
                    )

                else:

                    st.markdown(
                        '<div class="result-status" '
                        'style="color:#4ade80;">'
                        '✅ Not Canceled'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    st.write(
                        "The model predicts that this booking "
                        "is likely to be maintained."
                    )

                st.markdown('</div>', unsafe_allow_html=True)

                st.write("Cancellation probability level")

                st.progress(probability)

            with r2:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.markdown(
                    '<div class="result-label">'
                    'Decision Threshold'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-value">'
                    f'{threshold:.0%}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.write(
                    "Probability at or above this threshold "
                    "is classified as Canceled."
                )

                st.markdown('</div>', unsafe_allow_html=True)

            st.caption(
                f"Selected Model: {metadata['selected_model']}"
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")

# =========================
# FOOTER
# =========================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:15px;">
        🏨 Hotel Booking Cancellation Predictor
        <br>
        Powered by Machine Learning | Streamlit
    </div>
    """,
    unsafe_allow_html=True
)