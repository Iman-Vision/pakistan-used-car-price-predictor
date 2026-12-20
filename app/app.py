"""AutoWorth PK - a Streamlit front end for the used-car price model."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import predict  # noqa: E402

ACCENT = "#2f6fed"

st.set_page_config(page_title="AutoWorth PK", page_icon="PK", layout="wide")


def select_index(options: list[str], preferred: str) -> int:
    return options.index(preferred) if preferred in options else 0


@st.cache_resource
def load_artifacts():
    """Load the saved pipeline and metadata once per session."""
    model = predict.load_model(ROOT / "models" / "best_model.joblib")
    metadata = predict.load_metadata(ROOT / "models" / "model_metadata.json")
    return model, metadata


@st.cache_data
def load_comparison() -> pd.DataFrame:
    """Read the saved model comparison table."""
    path = ROOT / "reports" / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def local_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700&display=swap');
        :root { --ink:#18201d; --muted:#738079; --line:#dde3df; --paper:#fbfcfa; --green:#315b4b; --soft:#edf3ef; }
        .stApp { background:#f3f5f2; font-family:'DM Sans',sans-serif; }
        .block-container { max-width:1120px; padding:24px 28px 36px; }
        header[data-testid="stHeader"], #MainMenu, footer { visibility:hidden; }
        h1,h2,h3,p,span,label { color:var(--ink); font-family:'DM Sans',sans-serif; }
        .nav {
            height:74px; display:flex; align-items:center; justify-content:space-between;
            border-bottom:1px solid var(--line); margin-bottom:28px;
        }
        .wordmark { display:flex; align-items:center; gap:12px; }
        .mark { width:38px; height:38px; border:1px solid #aebbb4; border-radius:50%; display:grid; place-items:center; font-family:'Manrope',sans-serif; font-size:12px; color:var(--green); background:#fff; }
        .name { font-family:'Manrope',sans-serif; font-size:18px; font-weight:700; letter-spacing:-.02em; }
        .nav-meta { color:var(--muted); font-size:12px; letter-spacing:.02em; }
        .intro { display:flex; justify-content:space-between; align-items:flex-end; margin-bottom:22px; }
        .intro h1 { font-family:'Manrope',sans-serif; font-size:34px; letter-spacing:-.04em; margin:0 0 6px; }
        .intro p { color:var(--muted); margin:0; font-size:14px; }
        .step { color:var(--green); font-size:12px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
        .form-shell { background:var(--paper); border:1px solid var(--line); border-radius:16px; padding:26px; }
        .form-head { display:flex; align-items:center; justify-content:space-between; padding-bottom:18px; border-bottom:1px solid #edf0ed; margin-bottom:20px; }
        .form-head strong { font-family:'Manrope',sans-serif; font-size:16px; }
        .form-head span { color:var(--muted); font-size:12px; }
        div[data-testid="stForm"] { border:0; padding:0; }
        div[data-testid="stForm"] label p { color:#59655f; font-size:12px; font-weight:700; margin-bottom:6px; }
        div[data-baseweb="select"] > div, input {
            background:#fff !important; color:#18201d !important; border:1px solid #cfd7d2 !important;
            border-radius:8px !important; min-height:48px;
        }
        div[data-baseweb="popover"] { color:#18201d; }
        div[data-testid="stFormSubmitButton"] button {
            background:var(--green); color:#fff; border:0; border-radius:8px;
            height:50px; margin-top:10px; font-size:14px; font-weight:700;
        }
        div[data-testid="stFormSubmitButton"] button:hover { background:#244838; color:#fff; }
        .result-shell { background:#18382d; border-radius:16px; min-height:518px; padding:28px; color:white; }
        .result-shell * { color:white; }
        .result-label { color:#bdccc5; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.12em; }
        .result-price { font-family:'Manrope',sans-serif; font-size:43px; line-height:1.08; letter-spacing:-.045em; margin:12px 0 18px; }
        .range-line { border-top:1px solid rgba(255,255,255,.16); border-bottom:1px solid rgba(255,255,255,.16); padding:14px 0; color:#dde9e3; font-size:13px; }
        .result-note { color:#bdccc5; font-size:12px; line-height:1.6; margin-top:18px; }
        div[data-testid="stMetric"] { background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.12); border-radius:8px; padding:12px; }
        div[data-testid="stMetricLabel"] p, div[data-testid="stMetricValue"] { color:white; }
        .stTabs [data-baseweb="tab-list"] { border-bottom:1px solid var(--line); gap:28px; }
        .stTabs [data-baseweb="tab"] { background:transparent; padding:10px 0 12px; }
        .stTabs [aria-selected="true"] { color:var(--green) !important; border-bottom:2px solid var(--green); }
        [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
        [data-testid="stVerticalBlockBorderWrapper"] { background:#fff !important; border:1px solid #dde3df !important; border-radius:14px !important; padding:22px !important; }
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] { gap:.75rem; }
        .nav-links { display:flex; gap:6px; }
        div[data-testid="stButton"] button {
            border:1px solid #d7ddd9; background:#fff; color:#18201d; border-radius:8px;
            min-height:40px; font-weight:700; box-shadow:none;
        }
        div[data-testid="stButton"] button:hover { border-color:#315b4b; color:#315b4b; }
        .nav-active button { background:#18201d !important; color:#fff !important; border-color:#18201d !important; }

        div[data-baseweb="input"]:focus-within, div[data-baseweb="select"]:focus-within { outline:2px solid #315b4b; outline-offset:1px; }
        input::placeholder { color:#8a948f !important; }

        @media (max-width: 900px) {
            .block-container { max-width:100%; padding:12px 16px 24px; }
            .nav { height:58px; margin-bottom:16px; }
            .mark { width:34px; height:34px; }
            .name { font-size:16px; }
            .nav-meta { display:none; }
            .intro { margin-bottom:14px; }
            .intro h1 { font-size:26px; }
            .intro p { max-width:320px; line-height:1.45; }
            .step { display:none; }
            section[data-testid="stColumns"] { flex-direction:column; }
            section[data-testid="stColumns"] > div { width:100% !important; flex:1 1 100% !important; }
            [data-testid="stVerticalBlockBorderWrapper"] { padding:18px !important; }
            .form-head { margin-bottom:14px; }
            .result-shell { min-height:0; }
        }

        @media (max-width: 560px) {
            .block-container { padding:8px 12px 20px; }
            .nav { height:52px; }
            .intro h1 { font-size:23px; }
            .intro p { font-size:13px; }
            .form-head span { display:none; }
            [data-testid="stVerticalBlockBorderWrapper"] { padding:14px !important; border-radius:10px !important; }
            div[data-testid="stForm"] label p { font-size:11px; }
            div[data-baseweb="select"] > div, input { min-height:44px !important; }
            div[data-testid="stFormSubmitButton"] button { height:46px; }
            .result-price { font-size:34px; }
            div[data-testid="stMetric"] { padding:10px; }
            div[data-testid="stMetricLabel"] p { font-size:11px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    local_css()
    st.markdown(
        """
        <div class="nav">
          <div class="wordmark"><div class="mark">AW</div><div class="name">AutoWorth PK</div></div>
          <div class="nav-meta">Used-car valuation · Pakistan</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, metadata = load_artifacts()

    if "page" not in st.session_state:
        st.session_state["page"] = "Estimate"

    nav_estimate, nav_details, nav_spacer = st.columns([1, 1, 5], gap="small")
    with nav_estimate:
        if st.button("Estimate", width="stretch", type="primary" if st.session_state["page"] == "Estimate" else "secondary"):
            st.session_state["page"] = "Estimate"
            st.rerun()
    with nav_details:
        if st.button("Model details", width="stretch", type="primary" if st.session_state["page"] == "Model details" else "secondary"):
            st.session_state["page"] = "Model details"
            st.rerun()

    st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)

    if st.session_state["page"] == "Estimate":
        st.markdown('<div class="intro"><div><h1>Estimate a vehicle</h1><p>Enter the listing details to calculate an indicative market value.</p></div><div class="step">Valuation tool</div></div>', unsafe_allow_html=True)

        categories = metadata["categories"]
        ranges = metadata["numeric_ranges"]
        year_min, year_max = ranges["year"]
        mileage_max = int(ranges["mileage_km"][1])
        engine_min, engine_max = ranges["engine_cc"]

        left, right = st.columns([1.48, 0.82], gap="large")

        with left:
            form_card = st.container(border=True)
            with form_card:
                st.markdown('<div class="form-head"><strong>Vehicle details</strong><span>Required fields</span></div>', unsafe_allow_html=True)
                with st.form("car_form"):
                    brand_col, model_col = st.columns(2)
                    with brand_col:
                        brand = st.selectbox("Brand", categories["brand"], index=select_index(categories["brand"], "Toyota"))
                        year = st.number_input("Model year", min_value=int(year_min), max_value=int(year_max), value=min(2018, int(year_max)), step=1)
                        fuel = st.selectbox("Fuel type", categories["fuel_type"])
                    with model_col:
                        model_name = st.selectbox("Model", categories["model"], index=select_index(categories["model"], "Corolla"))
                        mileage = st.number_input("Mileage (km)", min_value=0, max_value=mileage_max, value=80000, step=1000)
                        transmission = st.selectbox("Transmission", categories["transmission"])

                    city_col, engine_col = st.columns(2)
                    with city_col:
                        city = st.selectbox("City", categories["city"], index=select_index(categories["city"], "Lahore"))
                    with engine_col:
                        engine_cc = st.number_input("Engine (cc)", min_value=int(engine_min), max_value=int(engine_max), value=min(1600, int(engine_max)), step=50)

                    variant = st.text_input("Variant (optional)", placeholder="For example, Altis 1.6")
                    submitted = st.form_submit_button("Calculate estimate", width="stretch")

        with right:
            result_card = st.container(border=True)
            with result_card:
                st.markdown('<div class="result-label">Estimated asking price</div>', unsafe_allow_html=True)
                if "estimate_price" not in st.session_state:
                    st.markdown('<div class="result-price" style="color:#18201d">PKR —</div>', unsafe_allow_html=True)
                    st.markdown('<div class="result-note" style="color:#738079">Complete the vehicle details to calculate an indicative value.</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-price" style="color:#18201d">{predict.format_pkr(st.session_state["estimate_price"])}</div>', unsafe_allow_html=True)
                    if st.session_state.get("estimate_range"):
                        low, high = st.session_state["estimate_range"]
                        st.markdown(f'<div class="range-line" style="color:#59655f;border-color:#e1e6e2">Likely range<br><strong>{predict.format_pkr(low)} – {predict.format_pkr(high)}</strong></div>', unsafe_allow_html=True)
                    st.markdown('<div class="result-note" style="color:#738079">Model estimate of an asking price, not a formal valuation.</div>', unsafe_allow_html=True)

                metric_left, metric_right = st.columns(2)
                with metric_left:
                    st.metric("Test MAE", "601,685 PKR")
                with metric_right:
                    st.metric("Test R²", "0.8862")

        if submitted:
            car = {
                "brand": brand,
                "model": model_name,
                "variant": variant or None,
                "year": year,
                "mileage_km": mileage,
                "fuel_type": fuel,
                "transmission": transmission,
                "engine_cc": engine_cc,
                "city": city,
            }
            try:
                price = float(predict.predict_price(car, model=model)[0])
                price_range = predict.predict_range(car)
                st.session_state["estimate_price"] = price
                if price_range is not None:
                    st.session_state["estimate_range"] = (float(price_range[0][0]), float(price_range[1][0]))
                st.rerun()
            except Exception as error:
                st.error(f"Unable to calculate an estimate: {error}")

    else:
        st.markdown('<div class="intro"><div><h1>Model details</h1><p>Performance, comparison and feature information.</p></div><div class="step">XGBoost selected</div></div>', unsafe_allow_html=True)
        comparison = load_comparison()
        if not comparison.empty:
            display = comparison[["Model", "Training Time (s)", "MAE", "RMSE", "R2", "CV MAE"]].copy()
            display["MAE"] = display["MAE"].round(0).astype(int)
            display["RMSE"] = display["RMSE"].round(0).astype(int)
            display["R2"] = display["R2"].round(4)
            display["CV MAE"] = display["CV MAE"].round(0).astype(int)
            st.dataframe(display, width="stretch", hide_index=True)

        top_features = metadata.get("top_features")
        if top_features:
            st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
            st.subheader("What drives the price")
            features = pd.DataFrame(top_features)
            features["MAE increase (PKR)"] = features["mae_increase_pkr"].round(0).astype(int)
            st.bar_chart(features.set_index("feature")["MAE increase (PKR)"])

        st.caption(f"Trained on {metadata['training_rows']:,} listings · Reference year {metadata['reference_year']}")


if __name__ == "__main__":
    main()
