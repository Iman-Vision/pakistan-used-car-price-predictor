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
        "bg": "#f3f5f7",
        "surface": "#ffffff",
        "panel": "#eaedf1",
        "text": "#0e1116",
        "muted": "#5a636e",
        "line": "#d9dee4",
        "accent": "#0b4f9e",
        "accent_soft": "#e7eef8",
        "on_accent": "#ffffff",
        "shadow": "0 1px 2px rgba(14, 17, 22, .06)",
        "scheme": "light",
    },
    "dark": {
        "bg": "#0b0e13",
        "surface": "#141922",
        "panel": "#1a212b",
        "text": "#e7ebf0",
        "muted": "#8b96a5",
        "line": "#252e3a",
        "accent": "#5aa2f0",
        "accent_soft": "#13233a",
        "on_accent": "#06121f",
        "shadow": "none",
        "scheme": "dark",
    },
}

# Figures written by the notebook pipeline, shown on the Model details page.
CHART_IMAGES = [
    ("01_price_distribution.png", "Used-car asking price distribution"),
    ("02_model_mae.png", "Test MAE by model"),
    ("03_training_time.png", "Training time by model"),
    ("04_pred_vs_actual.png", "Predicted vs actual price (best model)"),
    ("05_residuals.png", "Residuals vs predicted price (best model)"),
    ("06_feature_importance.png", "Top permutation importances (MAE increase)"),
]

CSS = Template(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, .stApp, .stApp button, .stApp input, .stApp select, .stApp textarea,
    [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"], [data-testid="stMetricLabel"] {
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                     "Helvetica Neue", Arial, sans-serif;
    }
    :root, .stApp {
        --background-color: $bg;
        --secondary-background-color: $surface;
        --text-color: $text;
        --primary-color: $accent;
        color-scheme: $scheme;
    }
    html, body, .stApp,
    [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
        background-color: $bg !important;
    }
    header[data-testid="stHeader"] { background: transparent !important; box-shadow: none !important; }
    /* the Streamlit toolbar carries the Deploy button, the main menu and the
       signed-in account list, none of which belong in the finished app */
    [data-testid="stToolbar"], [data-testid="stAppDeployButton"],
    [data-testid="stMainMenu"], [data-testid="stToolbarActions"],
    [data-testid="stStatusWidget"] { display: none !important; visibility: hidden !important; }
    .block-container { max-width: 1200px; padding: .9rem 2rem 3rem; }
    [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: .8rem; }

    /* ---- form controls -------------------------------------------------- */
    /* Streamlit 1.68 draws its controls with react-aria, not baseweb, and the
       background sits on a wrapper div rather than on the input itself, so both
       the wrapper and the input have to be repainted. */
    .stApp .stSelectbox div[role="group"],
    .stApp .stSelectbox input,
    .stApp .stSelectbox div[role="group"] button,
    .stApp [data-testid="stTextInputRootElement"],
    .stApp [data-testid="stTextInputRootElement"] *,
    .stApp [data-testid="stNumberInputContainer"],
    .stApp [data-testid="stNumberInputContainer"] * {
        background-color: $surface !important;
        color: $text !important;
        -webkit-text-fill-color: $text !important;
        border-color: $line !important;
        box-shadow: none !important;
    }
    .stApp .stSelectbox div[role="group"],
    .stApp [data-testid="stTextInputRootElement"],
    .stApp [data-testid="stNumberInputContainer"] {
        border: 1px solid $line !important; border-radius: 9px !important;
    }
    .stApp .stSelectbox div[role="group"]:focus-within,
    .stApp [data-testid="stTextInputRootElement"]:focus-within,
    .stApp [data-testid="stNumberInputContainer"]:focus-within {
        border-color: $accent !important;
    }
    .stApp .stSelectbox div[role="group"] svg { fill: $text !important; color: $text !important; }
    .stApp input::placeholder, .stApp textarea::placeholder {
        color: $muted !important; -webkit-text-fill-color: $muted !important; opacity: 1 !important;
    }
    .stApp input:disabled, .stApp input[readonly] { opacity: 1 !important; }

    /* the dropdown menu is portalled to the body, so it is styled globally */
    [role="listbox"], [role="option"] {
        background-color: $surface !important;
        color: $text !important;
    }
    [role="listbox"] *, [role="option"] * {
        color: $text !important;
        -webkit-text-fill-color: $text !important;
    }
    [role="option"]:hover, [role="option"][aria-selected="true"],
    [role="option"][data-focused="true"] {
        background-color: $panel !important;
    }

    /* ---- text ----------------------------------------------------------- */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stToggle"] label p,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] p,
    [data-testid="stExpander"] li,
    [data-testid="stExpander"] span,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div,
    table.cmp th, table.cmp td, .bar-label, .bar-value { color: $text; }
    [data-testid="stExpander"] summary svg { fill: $text; }
    [data-testid="stCaptionContainer"] p { color: $muted !important; }
    [data-testid="stWidgetLabel"] p { color: $muted !important; font-size: .8rem !important;
                                     font-weight: 600 !important; }

    hr, [data-testid="stDivider"] { border-color: $line !important; margin: .7rem 0 !important; }
    /* Streamlit 1.68 draws the st.container(border=True) frame on the vertical
       block itself and tags it with this emotion class; there is no
       stVerticalBlockBorderWrapper element any more. */
    [data-testid="stVerticalBlock"].st-emotion-cache-1wi932x,
    [data-testid="stVerticalBlock"][data-test-wrap]:not(.st-key-views) {
        border-color: $line !important; background-color: $surface !important;
        border-radius: 12px !important; box-shadow: $shadow;
    }
    [data-testid="stExpander"] details {
        background-color: $surface !important; border: 1px solid $line !important;
        border-radius: 12px !important;
    }

    /* ---- buttons -------------------------------------------------------- */
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"],
    button[kind="primary"], button[kind="primaryFormSubmit"] {
        background-color: $accent !important; border: 1px solid $accent !important;
    }
    [data-testid="stBaseButton-secondary"], button[kind="secondary"] {
        background-color: $surface !important; border: 1px solid $line !important;
    }
    .stApp [data-testid="stBaseButton-secondary"]:hover,
    .stApp button[kind="secondary"]:hover {
        background-color: $panel !important; border-color: $accent !important;
    }
    .stApp [data-testid="stBaseButton-primary"]:hover,
    .stApp [data-testid="stBaseButton-primaryFormSubmit"]:hover,
    .stApp button[kind="primary"]:hover,
    .stApp button[kind="primaryFormSubmit"]:hover {
        background-color: $accent !important; border-color: $accent !important;
    }
    .stApp [data-testid^="stBaseButton"] p, .stApp button[kind] p {
        color: $text !important; -webkit-text-fill-color: $text !important;
        font-weight: 600 !important;
    }
    .stApp [data-testid="stBaseButton-primary"] p,
    .stApp [data-testid="stBaseButton-primaryFormSubmit"] p,
    .stApp button[kind="primary"] p,
    .stApp button[kind="primaryFormSubmit"] p,
    .stApp [data-testid="stBaseButton-primary"]:hover p,
    .stApp button[kind="primary"]:hover p {
        color: $on_accent !important; -webkit-text-fill-color: $on_accent !important;
    }
    /* press feedback: the button visibly sinks while it is being clicked */
    .stApp [data-testid^="stBaseButton"]:active,
    .stApp button[kind]:active { transform: translateY(1px) scale(.99); }

    /* ---- view switch: two buttons joined into one segmented control ------ */
    .st-key-views { margin-top: 1rem; margin-bottom: .55rem; }
    .st-key-views [data-testid="stHorizontalBlock"] { gap: 0 !important; }
    .st-key-views [data-testid="stBaseButton-secondary"],
    .st-key-views button[kind="secondary"] {
        background-color: $surface !important; border: 1px solid $line !important;
        border-radius: 0 !important; box-shadow: none !important;
    }
    .st-key-views [data-testid="stBaseButton-secondary"] p,
    .st-key-views button[kind="secondary"] p {
        color: $muted !important; -webkit-text-fill-color: $muted !important;
    }
    .st-key-views [data-testid="stBaseButton-secondary"]:hover,
    .st-key-views button[kind="secondary"]:hover {
        background-color: $panel !important; border-color: $line !important;
    }
    .st-key-views [data-testid="stBaseButton-secondary"]:hover p {
        color: $text !important; -webkit-text-fill-color: $text !important;
    }
    .st-key-views [data-testid="stBaseButton-primary"] {
        background-color: $accent !important; border: 1px solid $accent !important;
        border-radius: 0 !important; box-shadow: none !important;
        position: relative; z-index: 1;
    }
    .st-key-view-estimate button { border-radius: 11px 0 0 11px !important; }
    .st-key-view-details button { border-radius: 0 11px 11px 0 !important; margin-left: -1px; }
    .st-key-views button { height: 2.6rem !important; }

    /* ---- metric cards --------------------------------------------------- */
    [data-testid="stMetric"] {
        background-color: $panel; border: 1px solid $line;
        border-radius: 12px; padding: .6rem .85rem;
    }
    [data-testid="stMetricLabel"] p { color: $muted !important; font-size: .74rem !important; }
    [data-testid="stMetricValue"] { font-size: 1.4rem !important; line-height: 1.25 !important; }
    [data-testid="stMetricValue"] > div {
        white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    }

    /* ---- app widgets ---------------------------------------------------- */
    .brand-row { display: flex; align-items: center; gap: .7rem; }
    .brand-mark { width: 2.35rem; height: 2.35rem; flex: none; border-radius: 11px;
                  display: grid; place-items: center; background-color: $accent;
                  color: $on_accent; font-size: .78rem; font-weight: 800;
                  letter-spacing: .02em; }
    .brand-name { font-size: 1.45rem; font-weight: 800; letter-spacing: -.035em; color: $text; }
    .brand-sub { color: $muted; font-size: .88rem; margin-top: .2rem; }
    .card-title { color: $text; font-size: 1rem; font-weight: 700; letter-spacing: -.01em; }
    .card-sub { color: $muted; font-size: .82rem; margin: .15rem 0 .85rem; }

    .stat-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
                  margin: .9rem 0 .2rem; background-color: $surface;
                  border: 1px solid $line; border-radius: 12px; overflow: hidden; }
    .stat-card { padding: .68rem 1rem; border-left: 1px solid $line; }
    .stat-card:first-child { border-left: none; }
    .stat-label { color: $muted; font-size: .66rem; font-weight: 650;
                  letter-spacing: .09em; text-transform: uppercase; }
    .stat-value { color: $text; font-size: 1.02rem; font-weight: 700;
                  margin-top: .2rem; font-variant-numeric: tabular-nums;
                  letter-spacing: -.015em; }

    .est-label { color: $muted; font-size: .72rem; font-weight: 650;
                 letter-spacing: .09em; text-transform: uppercase; }
    .est-price { font-size: 2.35rem; font-weight: 800; letter-spacing: -.04em;
                 line-height: 1.05; margin: .5rem 0 .1rem; color: $text;
                 font-variant-numeric: tabular-nums; }
    .est-price.muted { color: $muted !important; }
    .est-note { color: $muted; font-size: .82rem; line-height: 1.6; }
    .est-range { display: inline-block; margin-top: .55rem; padding: .28rem .6rem;
                 background-color: $accent_soft; border-radius: 8px;
                 font-size: .82rem; color: $text; }
    .est-range strong { color: $text; font-weight: 700; }

    /* the result card is the focal point: a soft accent wash behind it.
       The extra bottom padding offsets Streamlit pulling the last row up by
       1rem, which otherwise leaves the spec panel sitting on the card edge. */
    .st-key-est-result {
        background-image: linear-gradient(180deg, $accent_soft, $surface 58%);
        padding-bottom: 2rem !important;
    }
    /* one-shot pop when a new price arrives, so the click is visibly confirmed */
    @keyframes estPop {
        0%   { opacity: 0; transform: translateY(9px) scale(.975); }
        58%  { opacity: 1; transform: translateY(0) scale(1.014); }
        100% { opacity: 1; transform: none; }
    }
    .est-price.fresh, .est-range.fresh { animation: estPop .55s cubic-bezier(.2, .7, .3, 1) both; }
    .est-badge { display: inline-block; margin-left: .5rem; padding: .16rem .5rem;
                 border-radius: 999px; vertical-align: middle;
                 background-color: $accent; color: $on_accent;
                 font-size: .64rem; font-weight: 750; letter-spacing: .06em;
                 text-transform: uppercase; }
    .est-empty { margin-top: .5rem; padding: 1.1rem .9rem; text-align: center;
                 border: 1px dashed $line; border-radius: 12px; background-color: $panel;
                 color: $muted; font-size: .84rem; line-height: 1.6; }
    .est-empty strong { color: $text; }

    .spec { background-color: $panel; border-radius: 12px; padding: .7rem .85rem; }
    .spec-title { color: $text; font-size: .95rem; font-weight: 700; }
    .spec-line { color: $muted; font-size: .8rem; line-height: 1.65;
                 margin-top: .1rem; }

    .section-title { color: $text; font-size: 1.05rem; font-weight: 700;
                     letter-spacing: -.01em; margin: .3rem 0 .5rem; }
    .section-sub { color: $muted; font-size: .82rem; margin: -.3rem 0 .7rem; }
    .bullet { color: $muted; font-size: .84rem; line-height: 1.6;
              padding-left: .95rem; position: relative; margin: .28rem 0; }
    .bullet::before { content: ""; position: absolute; left: 0; top: .55em;
                      width: 5px; height: 5px; border-radius: 50%;
                      background-color: $accent; }
    .bullet strong { color: $text; }

    .footer { border-top: 1px solid $line; margin-top: 2rem; padding-top: .9rem;
              color: $muted; font-size: .78rem; }

    table.cmp { width: 100%; border-collapse: collapse; font-size: .86rem; }
    table.cmp th, table.cmp td { text-align: right; padding: .6rem .7rem;
                                 border-bottom: 1px solid $line; }
    table.cmp th:first-child, table.cmp td:first-child { text-align: left; }
    table.cmp thead th { color: $muted; font-weight: 650; }
    table.cmp tbody tr:last-child td { border-bottom: none; }
    table.cmp tbody tr:hover { background-color: $panel; }
    .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }

    .bar-row { display: grid; grid-template-columns: 130px 1fr 110px; align-items: center;
               gap: .7rem; margin: .45rem 0; font-size: .84rem; }
    .bar-track { background-color: $panel; border-radius: 6px; height: 10px; overflow: hidden; }
    .bar-fill { background-color: $accent; height: 100%; border-radius: 6px; }
    .bar-value { color: $muted; text-align: right; font-variant-numeric: tabular-nums; }

    @media (max-width: 720px) {
        .block-container { padding: .8rem 1rem 2.2rem !important; }
        .est-price { font-size: clamp(1.7rem, 8vw, 2.2rem); }
        .stat-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: .7rem !important; }
        [data-testid="stHorizontalBlock"] > div { flex: 1 1 100% !important; min-width: 100% !important; }
        .st-key-views [data-testid="stHorizontalBlock"] { gap: 0 !important; }
        .st-key-views [data-testid="stHorizontalBlock"] > div {
            flex: 1 1 42% !important; min-width: 42% !important;
        }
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


def format_amount(value: float) -> str:
    """Amount in crore or lakh, without the currency prefix."""
    value = float(value)
    if value >= 1e7:
        return f"{value / 1e7:.2f} crore"
    if value >= 1e5:
        return f"{value / 1e5:.2f} lakh"
    return f"{value:,.0f}"


def html_stats(items: list[tuple[str, str]]) -> str:
    cards = "".join(
        f'<div class="stat-card"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div></div>'
        for label, value in items
    )
    return f'<div class="stat-strip">{cards}</div>'


def render_header() -> None:
    brand_col, toggle_col = st.columns([3, 1], vertical_alignment="center")
    with brand_col:
        st.markdown(
            '<div class="brand-row">'
            '<div class="brand-mark">AW</div>'
            "<div>"
            '<div class="brand-name">AutoWorth PK</div>'
            '<div class="brand-sub">Estimate a used car asking price from its specs</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )
    with toggle_col:
        st.toggle("Dark mode", key="dark_mode")


def render_stats(metadata: dict) -> None:
    metrics = metadata["test_metrics"]
    st.markdown(
        html_stats(
            [
                ("Dataset", f"{metadata['training_rows'] + metadata['test_rows']:,} listings"),
                ("Inputs", f"{len(metadata['input_features'])} features"),
                ("Test MAE", f"PKR {format_amount(metrics['MAE'])}"),
                ("Test R\u00b2", f"{metrics['R2']:.4f}"),
            ]
        ),
        unsafe_allow_html=True,
    )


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


def html_spec(car: dict) -> str:
    """Compact summary of the specs currently in the form."""
    title = f"{car['brand']} {car['model']}"
    if car["variant"]:
        title += f" {car['variant']}"
    lines = [
        f"{car['year']} \u00b7 {car['mileage_km']:,.0f} km",
        f"{car['fuel_type']} \u00b7 {car['transmission']}",
        f"{car['city']} \u00b7 {car['engine_cc']:,.0f} cc",
    ]
    body = "".join(f'<div class="spec-line">{line}</div>' for line in lines)
    return f'<div class="spec"><div class="spec-title">{title}</div>{body}</div>'


def html_bullets(lines: list[str]) -> str:
    return "".join(f'<div class="bullet">{line}</div>' for line in lines)


def estimate_view(model, metadata) -> None:
    categories = metadata["categories"]
    ranges = metadata["numeric_ranges"]
    year_min, year_max = ranges["year"]
    mileage_max = int(ranges["mileage_km"][1])
    engine_min, engine_max = ranges["engine_cc"]

    left, right = st.columns([1.15, 1], gap="medium")

    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Vehicle details</div>'
                '<div class="card-sub">Pick the specs that match the car you are pricing.</div>',
                unsafe_allow_html=True,
            )
            with st.form("car_form"):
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

    car = {
        "brand": brand,
        "model": model_name,
        "variant": variant,
        "year": year,
        "mileage_km": mileage,
        "fuel_type": fuel,
        "transmission": transmission,
        "engine_cc": engine_cc,
        "city": city,
    }

    with right:
        with st.container(border=True, key="est-result"):
            fresh = st.session_state.pop("estimate_fresh", False)
            if fresh:
                accent = PALETTES["dark" if st.session_state.get("dark_mode") else "light"]["accent"]
                st.markdown(
                    "<style>"
                    "@keyframes estFlash{0%{box-shadow:0 0 0 0 " + accent + "66;}"
                    "100%{box-shadow:0 0 0 13px " + accent + "00;}}"
                    ".st-key-est-result{animation:estFlash .9s ease-out;}"
                    "</style>",
                    unsafe_allow_html=True,
                )
            st.markdown('<div class="est-label">Estimated asking price</div>', unsafe_allow_html=True)
            price = st.session_state.get("estimate_price")
            if price is None:
                st.markdown(
                    '<div class="est-price muted">PKR &mdash;</div>'
                    '<div class="est-empty">Enter the vehicle details on the left and press '
                    "<strong>Estimate price</strong> to see an indicative market value.</div>",
                    unsafe_allow_html=True,
                )
            else:
                badge = '<span class="est-badge">Updated</span>' if fresh else ""
                st.markdown(
                    f'<div class="est-price{" fresh" if fresh else ""}">'
                    f"PKR {format_amount(price)}{badge}</div>",
                    unsafe_allow_html=True,
                )
                price_range = st.session_state.get("estimate_range")
                if price_range:
                    low, high = price_range
                    st.markdown(
                        f'<div class="est-range{" fresh" if fresh else ""}">Likely range &nbsp;'
                        f"<strong>PKR {format_amount(low)} &ndash; "
                        f"{format_amount(high)}</strong></div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    '<div class="est-note" style="margin-top:.7rem">Indicative asking price, '
                    "not a formal valuation.</div>",
                    unsafe_allow_html=True,
                )
            st.markdown(html_spec(car), unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown(
                '<div class="section-title">How the estimate is produced</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                html_bullets(
                    [
                        "Nine inputs (brand, model, variant, year, mileage, fuel, transmission, "
                        "engine size, city) go through <strong>one scikit-learn pipeline</strong>, "
                        "so no preprocessing leaks from the test set.",
                        "The pipeline derives car age, kilometres per year and an engine band, then "
                        "imputes, scales and encodes them on training rows only. Feature selection "
                        "was tested and rejected because it made cross-validated MAE worse.",
                        "Six model families were compared with five-fold cross-validation; "
                        "<strong>XGBoost</strong> won on cross-validated MAE and is retrained on all "
                        f"{metadata['training_rows']:,} training rows.",
                        "The range comes from two saved quantile models and covers "
                        "<strong>77.0 percent</strong> of the test listings.",
                    ]
                ),
                unsafe_allow_html=True,
            )

    if submitted:
        payload = {key: (value or None) if key == "variant" else value for key, value in car.items()}
        with st.spinner("Pricing this car\u2026"):
            try:
                price = float(predict.predict_price(payload, model=model)[0])
                price_range = predict.predict_range(payload)
            except Exception as error:
                st.error(f"Unable to calculate an estimate: {error}")
            else:
                st.session_state["estimate_price"] = price
                if price_range is not None:
                    st.session_state["estimate_range"] = (
                        float(price_range[0][0]),
                        float(price_range[1][0]),
                    )
                # consumed on the next run to play the confirmation animation
                st.session_state["estimate_fresh"] = True
                st.rerun()


def details_view(metadata) -> None:
    test_metrics = metadata["test_metrics"]
    first, second, third = st.columns(3)
    first.metric("Test MAE (PKR)", f"{test_metrics['MAE']:,.0f}")
    second.metric("Test RMSE (PKR)", f"{test_metrics['RMSE']:,.0f}")
    third.metric("Test R\u00b2", f"{test_metrics['R2']:.4f}")

    comparison = load_comparison()
    if not comparison.empty:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Model comparison</div>'
                '<div class="section-sub">Sorted by test mean absolute error.</div>',
                unsafe_allow_html=True,
            )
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
                    ["Model", "Training Time (s)", "MAE (PKR)", "RMSE (PKR)", "R\u00b2",
                     "CV MAE (PKR)"],
                ),
                unsafe_allow_html=True,
            )

    top_features = metadata.get("top_features")
    if top_features:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">What drives the price</div>'
                '<div class="section-sub">Permutation importance: the test MAE increase in PKR '
                "when a feature is shuffled.</div>",
                unsafe_allow_html=True,
            )
            items = [(item["feature"], float(item["mae_increase_pkr"])) for item in top_features]
            st.markdown(html_bars(items), unsafe_allow_html=True)

    available = [(name, caption) for name, caption in CHART_IMAGES
                 if (ROOT / "images" / name).exists()]
    if available:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Training charts</div>'
                '<div class="section-sub">The figures saved by the notebook pipeline.</div>',
                unsafe_allow_html=True,
            )
            for start in range(0, len(available), 2):
                columns = st.columns(2, gap="medium")
                for column, (name, caption) in zip(columns, available[start:start + 2]):
                    column.image(
                        str(ROOT / "images" / name), caption=caption, width="stretch"
                    )

    st.caption(
        f"Trained on {metadata['training_rows']:,} listings \u00b7 "
        f"{test_metrics['MAPE']:.2f} percent mean absolute percentage error \u00b7 "
        f"Reference year {metadata['reference_year']}"
    )


def set_view(name: str) -> None:
    """Callback so the switch repaints before the script reruns."""
    st.session_state["view"] = name


def view_switch() -> str:
    """Estimate / Model details segmented switch built from two styled buttons."""
    if "view" not in st.session_state:
        st.session_state["view"] = "Estimate"
    current = st.session_state["view"]
    with st.container(key="views"):
        columns = st.columns([1, 1, 4], gap="small")
        for column, name, key in zip(columns, ("Estimate", "Model details"),
                                     ("view-estimate", "view-details")):
            column.button(
                name,
                key=key,
                width="stretch",
                type="primary" if current == name else "secondary",
                on_click=set_view,
                args=(name,),
            )
    return str(st.session_state["view"])


def main() -> None:
    theme = "dark" if st.session_state.get("dark_mode") else "light"
    apply_style(theme)

    model, metadata = load_artifacts()
    render_header()

    view = view_switch()

    if view == "Model details":
        details_view(metadata)
    else:
        render_stats(metadata)
        estimate_view(model, metadata)

    st.markdown(
        '<div class="footer">AutoWorth PK \u00b7 Trained on public PakWheels listings \u00b7 '
        "Estimates are indicative only and are not a formal valuation.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
