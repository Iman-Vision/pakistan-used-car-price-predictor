"""AutoWorth PK - a Streamlit front end for the used-car price model."""
from __future__ import annotations

import sys
from pathlib import Path
from string import Template

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import predict  # noqa: E402

st.set_page_config(page_title="AutoWorth PK", page_icon="PK", layout="wide")

PALETTES = {
    "light": {
        "bg": "#ffffff",
        "surface": "#ffffff",
        "panel": "#f4f6f5",
        "text": "#17211d",
        "muted": "#6b7280",
        "line": "#e5e7eb",
        "accent": "#0f766e",
        "on_accent": "#ffffff",
        "scheme": "light",
    },
    "dark": {
        "bg": "#0d1411",
        "surface": "#141d19",
        "panel": "#1a2621",
        "text": "#e8eeeb",
        "muted": "#93a29b",
        "line": "#2b3a33",
        "accent": "#2fbfa6",
        "on_accent": "#04231d",
        "scheme": "dark",
    },
}

CSS = Template(
    """
    <style>
    :root, .stApp {
        --background-color: $bg;
        --secondary-background-color: $panel;
        --text-color: $text;
        --primary-color: $accent;
        color-scheme: $scheme;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: $bg !important;
    }
    .stApp, .stApp * { -webkit-text-fill-color: currentColor; }
    .block-container { max-width: 1040px; padding-top: 2.2rem; padding-bottom: 3rem; }
    header[data-testid="stHeader"] { background: transparent; }

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stToggle"] label p { color: $text; }

    .brand-name { font-size: 1.2rem; font-weight: 700; letter-spacing: -.02em; color: $text; }
    .brand-sub { color: $muted; font-size: .82rem; margin-top: .15rem; }
    .est-label { color: $muted; font-size: .74rem; font-weight: 600;
                 letter-spacing: .09em; text-transform: uppercase; }
    .est-price { font-size: 2.5rem; font-weight: 700; letter-spacing: -.03em;
                 line-height: 1.1; margin: .45rem 0 .3rem; color: $text; }
    .est-price.muted { color: $muted; }
    .est-note { color: $muted; font-size: .8rem; line-height: 1.55; }
    .est-range { border-top: 1px solid $line; margin-top: 1.1rem; padding-top: .85rem;
                 font-size: .92rem; color: $muted; }
    .est-range strong { color: $text; }

    hr, [data-testid="stDivider"] { border-color: $line !important; }
    [data-testid="stVerticalBlockBorderWrapper"] { border-color: $line !important; }

    div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {
        background-color: $surface !important; border-color: $line !important;
    }
    .stApp input, .stApp textarea, .stApp select,
    .stApp div[data-baseweb="select"] div,
    .stApp div[data-baseweb="select"] span,
    .stApp div[data-baseweb="input"] input,
    .stApp [data-testid="stNumberInput"] input {
        color: $text !important;
        -webkit-text-fill-color: $text !important;
    }
    .stApp input::placeholder, .stApp textarea::placeholder {
        color: $muted !important; -webkit-text-fill-color: $muted !important;
    }
    [data-testid="stNumberInput"] button {
        background-color: $surface !important; border-color: $line !important;
        color: $text !important;
    }
    div[data-baseweb="popover"] div, ul[role="listbox"], li[role="option"] {
        background-color: $surface !important; color: $text !important;
    }
    [data-testid="stSegmentedControl"] button, div[role="radiogroup"] button {
        background-color: $surface !important; color: $text !important; border-color: $line !important;
    }

    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"],
    button[kind="primary"], button[kind="primaryFormSubmit"] {
        background-color: $accent !important; border: 1px solid $accent !important;
    }
    .stApp [data-testid="stBaseButton-primary"] p,
    .stApp [data-testid="stBaseButton-primaryFormSubmit"] p,
    .stApp button[kind="primary"] p,
    .stApp button[kind="primaryFormSubmit"] p {
        color: $on_accent !important;
    }

    [data-testid="stMetric"] { background-color: $panel; border: 1px solid $line;
                               border-radius: 10px; padding: 12px 14px; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div,
    [data-testid="stMetricLabel"] p { color: $text !important; }
    [data-testid="stCaptionContainer"] p { color: $muted !important; }

    table.cmp { width: 100%; border-collapse: collapse; font-size: .86rem; }
    table.cmp th, table.cmp td { text-align: right; padding: .55rem .7rem;
                                 border-bottom: 1px solid $line; color: $text; }
    table.cmp th:first-child, table.cmp td:first-child { text-align: left; }
    table.cmp thead th { color: $muted; font-weight: 600; }
    .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }

    .bar-row { display: grid; grid-template-columns: 130px 1fr 110px; align-items: center;
               gap: .7rem; margin: .4rem 0; font-size: .84rem; }
    .bar-label { color: $text; }
    .bar-track { background-color: $panel; border-radius: 6px; height: 10px; overflow: hidden; }
    .bar-fill { background-color: $accent; height: 100%; border-radius: 6px; }
    .bar-value { color: $muted; text-align: right; font-variant-numeric: tabular-nums; }

    @media (max-width: 720px) {
        .block-container { padding: 1.2rem 1rem 2.4rem !important; }
        .est-price { font-size: clamp(1.7rem, 8vw, 2.2rem); }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: .7rem !important; }
        [data-testid="stHorizontalBlock"] > div { flex: 1 1 100% !important; min-width: 100% !important; }
        table.cmp { font-size: .76rem; }
        table.cmp th, table.cmp td { padding: .45rem .5rem; }
        .bar-row { grid-template-columns: 1fr auto; row-gap: .3rem;
                   grid-template-areas: "label value" "track track"; }
        .bar-label { grid-area: label; }
        .bar-value { grid-area: value; }
        .bar-track { grid-area: track; }
    }
    </style>
    """
)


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


def select_index(options: list[str], preferred: str) -> int:
    return options.index(preferred) if preferred in options else 0


def apply_style(theme: str) -> None:
    st.markdown(CSS.substitute(**PALETTES[theme]), unsafe_allow_html=True)


def render_header() -> None:
    brand_col, toggle_col = st.columns([3, 1], vertical_alignment="center")
    with brand_col:
        st.markdown(
            '<div class="brand-name">AutoWorth PK</div>'
            '<div class="brand-sub">Used-car price estimator for Pakistan</div>',
            unsafe_allow_html=True,
        )
    with toggle_col:
        st.toggle("Dark mode", key="dark_mode")


def html_table(rows: list[dict], columns: list[str]) -> str:
    head = "".join(f"<th>{name}</th>" for name in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{row[name]}</td>" for name in columns) + "</tr>" for row in rows
    )
    return (
        f'<div class="table-wrap"><table class="cmp">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def html_bars(items: list[tuple[str, float]]) -> str:
    top = max(value for _, value in items) or 1
    rows = []
    for label, value in items:
        width = value / top * 100
        rows.append(
            f'<div class="bar-row"><span class="bar-label">{label}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%"></div></div>'
            f'<span class="bar-value">{value:,.0f}</span></div>'
        )
    return "".join(rows)


def estimate_view(model, metadata) -> None:
    categories = metadata["categories"]
    ranges = metadata["numeric_ranges"]
    year_min, year_max = ranges["year"]
    mileage_max = int(ranges["mileage_km"][1])
    engine_min, engine_max = ranges["engine_cc"]

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        with st.form("car_form"):
            st.markdown("**Vehicle details**")
            brand = st.selectbox(
                "Brand", categories["brand"], index=select_index(categories["brand"], "Toyota")
            )
            model_name = st.selectbox(
                "Model", categories["model"], index=select_index(categories["model"], "Corolla")
            )
            col_a, col_b = st.columns(2)
            with col_a:
                year = st.number_input(
                    "Model year", min_value=int(year_min), max_value=int(year_max),
                    value=min(2018, int(year_max)), step=1,
                )
                mileage = st.number_input(
                    "Mileage (km)", min_value=0, max_value=mileage_max,
                    value=80000, step=1000,
                )
                engine_cc = st.number_input(
                    "Engine (cc)", min_value=int(engine_min), max_value=int(engine_max),
                    value=min(1600, int(engine_max)), step=50,
                )
            with col_b:
                fuel = st.selectbox("Fuel type", categories["fuel_type"])
                transmission = st.selectbox("Transmission", categories["transmission"])
                city = st.selectbox(
                    "City", categories["city"], index=select_index(categories["city"], "Lahore")
                )
            variant = st.text_input("Variant (optional)", placeholder="For example, Altis 1.6")
            submitted = st.form_submit_button("Estimate price", type="primary", width="stretch")

    with right:
        with st.container(border=True):
            st.markdown('<div class="est-label">Estimated asking price</div>', unsafe_allow_html=True)
            price = st.session_state.get("estimate_price")
            if price is None:
                st.markdown('<div class="est-price muted">PKR —</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="est-note">Enter the vehicle details to see an indicative '
                    "market value.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(f'<div class="est-price">{predict.format_pkr(price)}</div>', unsafe_allow_html=True)
                price_range = st.session_state.get("estimate_range")
                if price_range:
                    low, high = price_range
                    st.markdown(
                        '<div class="est-range">Likely range<br>'
                        f"<strong>{predict.format_pkr(low)} – {predict.format_pkr(high)}</strong></div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    '<div class="est-note" style="margin-top:1rem">Model estimate of an asking '
                    "price, not a formal valuation.</div>",
                    unsafe_allow_html=True,
                )
            st.divider()
            metric_left, metric_right = st.columns(2)
            metric_left.metric("Test MAE", "601,685 PKR")
            metric_right.metric("Test R\u00b2", "0.8862")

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
            st.session_state["estimate_price"] = price
            price_range = predict.predict_range(car)
            if price_range is not None:
                st.session_state["estimate_range"] = (
                    float(price_range[0][0]),
                    float(price_range[1][0]),
                )
            st.rerun()
        except Exception as error:
            st.error(f"Unable to calculate an estimate: {error}")


def details_view(metadata) -> None:
    test_metrics = metadata["test_metrics"]
    first, second, third = st.columns(3)
    first.metric("Test MAE", f"{test_metrics['MAE']:,.0f} PKR")
    second.metric("Test RMSE", f"{test_metrics['RMSE']:,.0f} PKR")
    third.metric("Test R\u00b2", f"{test_metrics['R2']:.4f}")

    comparison = load_comparison()
    if not comparison.empty:
        st.subheader("Model comparison")
        rows = [
            {
                "Model": row["Model"],
                "Training Time (s)": f"{row['Training Time (s)']:,.2f}",
                "MAE (PKR)": f"{row['MAE']:,.0f}",
                "RMSE (PKR)": f"{row['RMSE']:,.0f}",
                "R\u00b2": f"{row['R2']:.4f}",
                "CV MAE (PKR)": f"{row['CV MAE']:,.0f}",
            }
            for _, row in comparison.iterrows()
        ]
        st.markdown(
            html_table(
                rows,
                ["Model", "Training Time (s)", "MAE (PKR)", "RMSE (PKR)", "R\u00b2", "CV MAE (PKR)"],
            ),
            unsafe_allow_html=True,
        )

    top_features = metadata.get("top_features")
    if top_features:
        st.subheader("What drives the price")
        st.caption("Permutation importance: the test MAE increase in PKR when a feature is shuffled")
        items = [(item["feature"], float(item["mae_increase_pkr"])) for item in top_features]
        st.markdown(html_bars(items), unsafe_allow_html=True)

    st.caption(
        f"Trained on {metadata['training_rows']:,} listings · "
        f"Reference year {metadata['reference_year']}"
    )


def main() -> None:
    theme = "dark" if st.session_state.get("dark_mode") else "light"
    apply_style(theme)
    render_header()

    model, metadata = load_artifacts()

    view = st.segmented_control(
        "View", ["Estimate", "Model details"], default="Estimate", label_visibility="collapsed"
    )
    st.divider()

    if view == "Model details":
        details_view(metadata)
    else:
        estimate_view(model, metadata)


if __name__ == "__main__":
    main()
