"""Streamlit client. All model predictions and database operations go through FastAPI."""

import base64
import json
import os
import uuid
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")
URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
INK, TEAL, ORANGE = "#183e40", "#08796b", "#bd5736"
SKY = '<div class="sky"></div>'
SAMPLE = dict(
    location="Whitefield",
    total_sqft=1350,
    bhk=3,
    bath=2,
    balcony=1,
    area_type="Super built-up Area",
)
AREA = ["Super built-up Area", "Built-up Area", "Plot Area", "Carpet Area"]
LABELS = dict(
    total_sqft="Floor area",
    bhk="Bedrooms",
    bath="Bathrooms",
    balcony="Balconies",
    location="Neighbourhood",
    area_type="Area type",
    sqft_per_bedroom="Area per bedroom",
    bath_missing="Bathroom data missing",
    balcony_missing="Balcony data missing",
)

st.set_page_config(page_title="Nivasa • Bengaluru home prices", page_icon="🏠", layout="wide")
css = (HERE / "style.css").read_text(encoding="utf-8")
for asset in ("skyline.svg", "brand.svg"):
    css = css.replace(
        asset, "data:image/svg+xml;base64," + base64.b64encode((HERE / asset).read_bytes()).decode()
    )
st.html("<style>" + css + "</style>")
if "session" not in st.session_state:
    st.session_state.session = uuid.uuid4().hex


def call(path, payload=None):
    headers = {"X-Session-ID": st.session_state.session, "X-API-Key": os.getenv("API_KEY", "")}
    try:
        response = requests.request(
            "POST" if payload is not None else "GET",
            URL + path,
            headers=headers,
            json=payload,
            timeout=(4, 60),
        )
        if response.status_code == 422:
            for issue in response.json()["detail"][:5]:
                loc = [f"row {i + 1}" if isinstance(i, int) else i for i in issue["loc"][1:]]
                st.error(" · ".join(loc + [issue["msg"]]))
            st.stop()
        if response.status_code == 401:
            st.error("The API keys differ. Check API_KEY in both services.")
            st.stop()
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        st.error(
            "Cannot reach the prediction service. Check the API terminal and API_URL, then retry."
        )
        if st.button("Retry"):
            st.rerun()
        st.stop()


def money(n):
    return f"₹{n / 100:,.2f} crore" if n >= 100 else f"₹{n:,.2f} lakh"


def heading(title, description):
    st.html(f"""<div class="topline"><div class="eyebrow">Bengaluru &nbsp; / &nbsp; Residential property</div>
    <span class="online">Model online</span></div><div class="title">{title}</div>
    <div class="deck">{description}</div>""")


def note(body):
    st.html('<div class="callout">' + body + "</div>")


def metrics(items):
    for col, (key, value) in zip(st.columns(len(items)), items):
        col.metric(key, value)


def bars(names, values, xlabel, colors=None, height=340):
    if colors is None:
        colors = TEAL
    fig = go.Figure(
        go.Bar(
            y=list(names),
            x=list(values),
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y} · %{x:,.2f}<extra></extra>",
            texttemplate="%{x:,.2f}",
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=5, t=12, r=65, b=8),
        xaxis_title=xlabel,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=INK,
        yaxis=dict(autorange="reversed", type="category", automargin=True),
        xaxis=dict(gridcolor="#dfe7e3", zerolinecolor=INK, automargin=True),
    )
    st.plotly_chart(fig, theme=None, use_container_width=True, config={"displayModeBar": False})


def flatten(rows):
    return pd.DataFrame(
        [
            {
                **x["property"],
                **{k: v for k, v in x.items() if k not in ("property", "warnings")},
                "warnings": " | ".join(x["warnings"]),
            }
            for x in rows
        ]
    )


def download_table(df, name):
    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        name + ".csv",
        "text/csv",
        icon=":material/download:",
    )


def inputs(prefix, place, area, beds):
    location = st.selectbox(
        "Neighbourhood",
        places,
        index=places.index(place) if place in places else 0,
        key=prefix + "location",
        accept_new_options=True,
    )
    area_type = st.selectbox("Area type", AREA, key=prefix + "type")
    a, b = st.columns(2)
    size = a.number_input("Floor area (sq ft)", 300, 10000, area, 50, key=prefix + "area")
    bhk = b.number_input("Bedrooms (BHK)", 1, 10, beds, key=prefix + "bhk")
    c, d = st.columns(2)
    bath = c.number_input("Bathrooms", 1, 12, 2, key=prefix + "bath")
    balcony = d.number_input("Balconies", 0, 3, 1, key=prefix + "balcony")
    return dict(
        location=location, total_sqft=size, bhk=bhk, bath=bath, balcony=balcony, area_type=area_type
    )


def card(result, example=False):
    p = result["property"]
    name = escape(p["location"])
    kind = "Example estimate" if example else "Estimated price"
    st.html(f"""<div class="quote"><div class="eyebrow">{kind}</div>
    <div class="amount">{money(result["price_lakh"])}</div>
    <div class="context">{name} &nbsp; · &nbsp; {p["bhk"]} BHK &nbsp; · &nbsp; {p["total_sqft"]:,.0f} sq ft</div>
    <div class="ruler"></div><div class="range"><span>{money(result["lower_lakh"])}</span>
    <span>{money(result["upper_lakh"])}</span></div>
    <div class="caption">90% prediction interval</div>{SKY}</div>""")
    for warning in result["warnings"]:
        st.warning(warning)


def local_explanation(prop):
    with st.spinner("Calculating SHAP contributions…"):
        result = call("/explain", prop)
    vals = pd.Series(result["effects_lakh"]).sort_values(key=abs, ascending=False)
    st.subheader("What shaped this estimate?")
    st.caption(
        f"The model starts at {money(result['base_lakh'])}. Green bars raise the estimate and rust bars lower it."
    )
    bars(
        [LABELS[v] for v in vals.index],
        vals,
        "Contribution in ₹ lakh",
        [TEAL if v >= 0 else ORANGE for v in vals],
        360,
    )
    st.caption(
        "Contributions explain the model’s behaviour. They do not measure the causal effect of renovations."
    )
    st.download_button(
        "Download explanation", json.dumps(result, indent=2), "explanation.json", "application/json"
    )


def home():
    heading(
        "Estimate a home’s value",
        "Explore historical prices by neighbourhood, floor area and layout.",
    )
    left, right = st.columns([1.07, 1], gap="large")
    with left:
        with st.form("quote_form", border=True):
            st.subheader("Property details")
            prop = inputs("valuation", "Whitefield", 1350, 3)
            submitted = st.form_submit_button(
                "Estimate price", type="primary", width="stretch", icon=":material/arrow_forward:"
            )
        if submitted:
            st.session_state.last = call("/predict", prop)
    with right:
        if "example" not in st.session_state:
            st.session_state.example = call("/preview", SAMPLE)
        result = st.session_state.get("last", st.session_state.example)
        card(result, "last" not in st.session_state)
        p = result["property"]
        region = market[market.location == p["location"]]
        rate = result["price_inr"] / p["total_sqft"]
        detail = f"<strong>₹{rate:,.0f} per sq ft</strong> for this estimate."
        if not region.empty:
            item = region.iloc[0]
            detail += (
                f" The local median was <b>₹{item.median_rate:,.0f}</b> per sq ft across "
                f"{int(item.listings):,} records."
            )
        note(detail)
        download_table(flatten([result]), "home_estimate")
    st.caption(
        "Based on a historical dataset. The interval targets 90% overall coverage. Errors rose sharply above ₹5 crore in the test set."
    )
    if st.toggle("Explain this estimate", key="local_explain"):
        local_explanation(p)


def compare():
    heading(
        "Compare two homes",
        "Keep the layout fixed to explore location, or change several features together.",
    )
    with st.form("comparison"):
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader("Home A")
            first = inputs("a", "Whitefield", 1350, 3)
        with b:
            st.subheader("Home B")
            second = inputs("b", "Hebbal", 1350, 3)
        if st.form_submit_button("Compare prices", type="primary"):
            st.session_state.pair = call("/batch-predict", {"properties": [first, second]})[
                "predictions"
            ]
    if "pair" in st.session_state:
        pair = st.session_state.pair
        for column, result in zip(st.columns(2), pair):
            with column:
                card(result)
        diff = pair[1]["price_lakh"] - pair[0]["price_lakh"]
        note(
            f"Home B is estimated at <b>{money(abs(diff))} {'more' if diff > 0 else 'less'}</b> than Home A."
            if diff
            else "Both homes have the same estimated price."
        )
        download_table(flatten(pair), "comparison")


def neighbourhoods():
    heading("Neighbourhoods", "Explore historical medians for areas with at least five records.")
    options = market.location.tolist()
    chosen = st.multiselect(
        "Choose up to 12 neighbourhoods", options, default=options[:7], max_selections=12
    )
    if not chosen:
        st.info("Select one or more neighbourhoods to compare.")
        return
    data = market[market.location.isin(chosen)]
    key = st.radio(
        "Measure",
        ["Median price", "Price per square foot"],
        horizontal=True,
        label_visibility="collapsed",
    )
    col, unit = (
        ("median_lakh", "Median price in ₹ lakh")
        if key == "Median price"
        else ("median_rate", "Median ₹ per sq ft")
    )
    data = data.sort_values(col, ascending=False)
    bars(data.location, data[col], unit, height=max(250, 45 * len(data)))
    st.dataframe(
        data.rename(
            columns=dict(
                location="Area",
                listings="Records",
                median_lakh="Median (₹ L)",
                median_sqft="Area (sq ft)",
                median_rate="₹ / sq ft",
                q25="25th pct (₹ L)",
                q75="75th pct (₹ L)",
            )
        ),
        hide_index=True,
        width="stretch",
    )
    download_table(data, "neighbourhoods")


def performance():
    heading(
        "Model performance",
        f"{info['model']} scored best on validation RMSE. The results below use {info['splits']['test']:,} held-out homes.",
    )
    test = info["test"]
    metrics(
        [
            ("Median abs. error", money(test["median_ae"])),
            ("Mean abs. error", money(test["mae"])),
            ("Test R²", f"{test['r2']:.3f}"),
            ("Interval coverage", f"{test['coverage']:.1%}"),
        ]
    )
    tab1, tab2, tab3 = st.tabs(["Model comparison", "Error analysis", "Diagnostics"])
    with tab1:
        table = pd.DataFrame(info["comparison"])
        st.subheader("Validation RMSE by model")
        st.caption(
            "Lower is better. Each model used the same three cross-validation folds and selection set."
        )
        bars(
            table.model,
            table.validation_rmse,
            "RMSE in ₹ lakh",
            [TEAL] + ["#699391"] * (len(table) - 1),
            270,
        )
        st.dataframe(
            table.drop(columns=["seconds", "params"]).round(3), hide_index=True, width="stretch"
        )
        st.caption(f"Test RMSE for the refitted winner was {money(test['rmse'])}.")
        download_table(table, "model_comparison")
    with tab2:
        key = st.selectbox(
            "Break down by",
            ["price_band", "size_band", "location", "bhk"],
            format_func=lambda k: dict(
                price_band="Price (₹ lakh)",
                size_band="Area (sq ft)",
                location="Neighbourhood",
                bhk="Bedrooms",
            )[k],
        )
        table = pd.DataFrame(info["errors"][key])
        st.caption(
            "MAE, bias and RMSE use ₹ lakh. Positive bias means the model underestimated prices. Coverage is a fraction."
        )
        st.dataframe(table.round(3), hide_index=True, width="stretch")
        note(
            "Interpret small groups carefully. Coverage across the whole dataset can hide large errors in expensive segments."
        )
        download_table(table, "error_by_" + key)
    with tab3:
        st.image(str(HERE.parent / "reports/figures/test_diagnostics.png"), width="stretch")
        st.json(info["params"])


def explanations():
    heading(
        "Price drivers",
        "See which inputs most influence predictions and explore one home in detail.",
    )
    if "last" in st.session_state:
        p = st.session_state.last["property"]
    else:
        p = SAMPLE
    global_tab, local_tab = st.tabs(["Across the dataset", "Last estimate"])
    with global_tab:
        st.subheader("Average size of each contribution")
        imp = pd.DataFrame(info["importance"])
        bars(
            [LABELS[v] for v in imp.feature],
            imp.mean_abs_shap_lakh,
            "Mean absolute SHAP value in ₹ lakh",
            height=365,
        )
        st.caption(
            "Averages use up to 160 held-out properties. Larger bars indicate stronger influence in either direction."
        )
        download_table(imp, "shap_importance")
    with local_tab:
        st.write(f"{p['location']} · {p['bhk']} BHK · {p['total_sqft']:,.0f} sq ft")
        if "last" not in st.session_state:
            st.caption("This is the example home. Submit a new estimate to change it.")
        local_explanation(p)


def upload():
    heading(
        "Batch estimates",
        "Upload up to 200 homes in a single CSV. Each row keeps its original position.",
    )
    st.download_button(
        "Download example CSV",
        (HERE.parent / "examples/homes.csv").read_bytes(),
        "homes.csv",
        "text/csv",
        icon=":material/download:",
    )
    st.caption(
        "Required columns are location, total_sqft and bhk. You can also include bath, balcony and area_type."
    )
    source = st.file_uploader("Select a CSV", type=["csv"])
    if source is None:
        return
    try:
        data = pd.read_csv(source, nrows=201)
    except (ValueError, UnicodeError, pd.errors.ParserError):
        st.error("Choose a readable UTF-8 CSV with a header row.")
        return
    if not 1 <= len(data) <= 200:
        st.error("Upload between 1 and 200 homes.")
        return
    st.dataframe(data.head(8), hide_index=True, width="stretch")
    if st.button("Estimate batch", type="primary"):
        body = json.loads(data.to_json(orient="records"))
        answers = call("/batch-predict", {"properties": body})["predictions"]
        st.session_state.uploaded = (source.file_id, answers)
    if st.session_state.get("uploaded", (None,))[0] == source.file_id:
        results = flatten(st.session_state.uploaded[1])
        st.dataframe(results, hide_index=True, width="stretch")
        download_table(results, "batch_estimates")


def history():
    heading(
        "History & monitoring",
        "Review saved estimates from this browser session, including comparisons and batches.",
    )
    rows = call("/prediction-history?limit=500")
    monitor = call("/monitor")
    if not rows:
        st.info("Submit an estimate to create your first history record.")
        return
    if monitor["observations"]:
        metrics(
            [
                ("Estimates", f"{monitor['observations']:,}"),
                ("Mean estimate", money(monitor["mean_prediction_lakh"])),
                ("Unseen locations", f"{monitor['unseen_share']:.1%}"),
                ("Drift check", monitor["status"].title()),
            ]
        )
    if monitor["status"] == "collecting":
        st.caption("Drift checks start at 30 estimates for the active model.")
    else:
        st.caption(
            "A distribution shift above 0.20 or more than 10% unseen locations triggers review. This is not an accuracy test."
        )
        st.dataframe(pd.DataFrame(monitor["features"]).T, width="stretch")
    table = flatten(rows)
    st.dataframe(
        table[
            [
                "created_utc",
                "location",
                "total_sqft",
                "bhk",
                "price_lakh",
                "lower_lakh",
                "upper_lakh",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    download_table(table, "history")
    st.caption("Latest 500 entries. Download before closing or reloading this session.")


pages = [
    ("home", "Estimate", home),
    ("compare_arrows", "Compare homes", compare),
    ("location_on", "Neighbourhoods", neighbourhoods),
    ("upload_file", "Batch estimates", upload),
    ("monitoring", "Performance", performance),
    ("insights", "Price drivers", explanations),
    ("history", "History & drift", history),
]
info = call("/model-info")
market = pd.DataFrame(call("/market"))
places = sorted(market.location.tolist())
if st.session_state.get("model_version") != info["version"]:
    for key in ("last", "pair", "uploaded", "example"):
        st.session_state.pop(key, None)
    st.session_state.model_version = info["version"]
with st.sidebar:
    st.html("""<div class="brand">Nivasa</div>
    <div class="sidecap">Workspace</div>""")
    pick = st.radio(
        "Workspace",
        range(len(pages)),
        format_func=lambda i: f":material/{pages[i][0]}:  {pages[i][1]}",
        label_visibility="collapsed",
    )
    st.html(f"""<div class="sidefoot"><strong>{info["model"]}</strong><br>{info["rows"]:,} historical records
    <br>Bengaluru, India<br><br>Portfolio by Tanmoy Dhar</div>""")
pages[pick][2]()
