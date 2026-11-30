
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="StockWise AI",
    page_icon="📦",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM UI STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background: #f7f9fc;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    padding: 18px !important;
    border-radius: 14px !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

/* Metric labels */
div[data-testid="stMetric"] label {
    color: #475569 !important;
}

/* Metric values */
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #111827 !important;
    font-weight: 700 !important;
}

/* Metric delta */
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #047857 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    border-right: 1px solid #e2e8f0;
}

/* Buttons */
div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* Headers */
h1, h2, h3 {
    font-weight: 700 !important;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📦 StockWise AI")

st.caption(
    "Inventory intelligence • Demand forecasting • "
    "Replenishment decisions"
)

st.info(
    "Demo mode uses synthetic retail sales data. "
    "Upload your own CSV to analyse your business data."
)


REQUIRED = {
    "date",
    "product",
    "units_sold",
    "stock_on_hand",
    "unit_cost",
    "lead_time_days"
}


# --------------------------------------------------
# GENERATE SYNTHETIC DATA
# --------------------------------------------------

@st.cache_data
def make_demo():

    rng = np.random.default_rng(17)

    dates = pd.date_range(
        end=pd.Timestamp.today().normalize(),
        periods=180,
        freq="D"
    )

    products = [
        ("Wireless Mouse", 24, 8, 5.5, 4),
        ("Mechanical Keyboard", 12, 5, 32.0, 7),
        ("USB-C Hub", 18, 7, 18.0, 6),
        ("Laptop Stand", 10, 4, 21.0, 5),
        ("Webcam", 8, 3, 29.0, 8),
        ("Headphones", 15, 6, 24.0, 6)
    ]

    rows = []

    for name, base_demand, stock, cost, lead in products:

        for i, d in enumerate(dates):

            weekly = 1.0 + (
                0.18 if d.dayofweek in (5, 6) else 0
            )

            trend = 1 + 0.0008 * i
            seasonal = 1 + 0.12 * np.sin(i / 13)

            demand = max(
                0,
                int(
                    rng.poisson(
                        max(
                            1,
                            base_demand * weekly * trend * seasonal
                        )
                    )
                )
            )

            # Artificial demand spikes
            if name == "Wireless Mouse" and i in (132, 151):
                demand *= 2

            rows.append([
                d.date(),
                name,
                demand,
                stock,
                cost,
                lead
            ])

            stock = max(0, stock - demand)

            if stock < base_demand * 2:
                stock += int(
                    base_demand * rng.uniform(7, 13)
                )

    return pd.DataFrame(
        rows,
        columns=[
            "date",
            "product",
            "units_sold",
            "stock_on_hand",
            "unit_cost",
            "lead_time_days"
        ]
    )


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_data(df):

    df = df.copy()

    df.columns = [
        str(c).strip().lower()
        for c in df.columns
    ]

    missing = REQUIRED - set(df.columns)

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(sorted(missing))
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    numeric_columns = [
        "units_sold",
        "stock_on_hand",
        "unit_cost",
        "lead_time_days"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(subset=list(REQUIRED))

    df = df[
        (df["units_sold"] >= 0)
        & (df["stock_on_hand"] >= 0)
        & (df["unit_cost"] >= 0)
        & (df["lead_time_days"] > 0)
    ]

    if df.empty:
        raise ValueError("No valid records found.")

    return df.sort_values("date")


# --------------------------------------------------
# DEMAND FORECASTING
# --------------------------------------------------

def forecast_series(series, horizon):

    s = (
        series.sort_index()
        .asfreq("D", fill_value=0)
        .astype(float)
    )

    recent = s.tail(28)

    if len(recent) < 7:

        avg = float(s.mean()) if len(s) else 0

        return np.repeat(
            max(0, avg),
            horizon
        )

    x = np.arange(len(recent))

    slope, intercept = np.polyfit(
        x,
        recent.values,
        1
    )

    baseline = float(
        recent.tail(14).mean()
    )

    future = []

    for i in range(1, horizon + 1):

        trend_value = (
            intercept
            + slope * (len(recent) - 1 + i)
        )

        value = (
            0.65 * baseline
            + 0.35 * trend_value
        )

        future.append(max(0, value))

    return np.array(future)


# --------------------------------------------------
# PRODUCT INSIGHTS
# --------------------------------------------------

def product_insights(df, product, horizon):

    p = df[
        df["product"] == product
    ].sort_values("date")

    daily = (
        p.groupby("date")["units_sold"]
        .sum()
        .asfreq("D", fill_value=0)
    )

    pred = forecast_series(
        daily,
        horizon
    )

    avg = float(
        daily.tail(28).mean()
    )

    std = float(
        daily.tail(28).std(ddof=0)
    )

    latest_stock = float(
        p.iloc[-1]["stock_on_hand"]
    )

    lead = int(
        max(1, round(p.iloc[-1]["lead_time_days"]))
    )

    safety = (
        1.65 * std * np.sqrt(lead)
    )

    reorder_point = (
        avg * lead + safety
    )

    target_stock = (
        avg * (lead + 30) + safety
    )

    reorder_qty = max(
        0,
        int(np.ceil(target_stock - latest_stock))
    )

    days_cover = (
        latest_stock / avg
        if avg > 0
        else float("inf")
    )

    if latest_stock <= avg * lead:
        risk = "Critical"

    elif latest_stock <= reorder_point:
        risk = "At risk"

    else:
        risk = "Healthy"

    return (
        p,
        daily,
        pred,
        avg,
        latest_stock,
        lead,
        safety,
        reorder_point,
        reorder_qty,
        days_cover,
        risk
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("📁 Data source")

uploaded = st.sidebar.file_uploader(
    "Upload sales CSV",
    type=["csv"]
)

if uploaded:

    try:

        data = clean_data(
            pd.read_csv(uploaded)
        )

        source_label = "Uploaded business data"

    except Exception as e:

        st.sidebar.error(str(e))

        data = clean_data(make_demo())

        source_label = "Synthetic demo data (fallback)"

else:

    data = clean_data(make_demo())

    source_label = "Synthetic demo data"


st.sidebar.caption(source_label)

horizon = st.sidebar.select_slider(
    "Forecast horizon (days)",
    options=[7, 14, 21, 30],
    value=14
)

products = sorted(
    data["product"].astype(str).unique()
)

selected = st.sidebar.selectbox(
    "Product to inspect",
    products
)


# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

total_products = data["product"].nunique()

latest = (
    data.sort_values("date")
    .groupby("product")
    .tail(1)
)

total_stock = int(
    latest["stock_on_hand"].sum()
)

at_risk = 0

for prod in products:

    vals = product_insights(
        data,
        prod,
        horizon
    )

    if vals[-1] != "Healthy":
        at_risk += 1


inventory_value = float(
    (
        latest["stock_on_hand"]
        * latest["unit_cost"]
    ).sum()
)

st.caption(
    f"Data period: {data['date'].min().date()} "
    f"to {data['date'].max().date()} "
    f"• {len(data):,} daily product records"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Products tracked",
    f"{total_products}"
)

c2.metric(
    "Units currently in stock",
    f"{total_stock:,}"
)

c3.metric(
    "Products needing attention",
    f"{at_risk}",
    delta="Review replenishment" if at_risk else "No immediate alerts"
)

c4.metric(
    "Estimated inventory value",
    f"₹{inventory_value:,.0f}"
)


# --------------------------------------------------
# MAIN TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🔮 Demand Forecast",
    "🚨 Risk & Anomalies",
    "🧠 Recommendations"
])


# --------------------------------------------------
# TAB 1: OVERVIEW
# --------------------------------------------------

with tab1:

    left, right = st.columns([1.5, 1])

    with left:

        daily_total = (
            data.groupby("date", as_index=False)
            ["units_sold"].sum()
        )

        fig = px.area(
            daily_total,
            x="date",
            y="units_sold",
            title="Daily Units Sold Across All Products"
        )

        fig.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=50, b=10),
            yaxis_title="Units sold",
            xaxis_title="Date"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        sales = (
            data.groupby("product", as_index=False)
            ["units_sold"]
            .sum()
            .sort_values(
                "units_sold",
                ascending=False
            )
        )

        fig2 = px.bar(
            sales,
            x="units_sold",
            y="product",
            orientation="h",
            title="Sales by Product"
        )

        fig2.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=50, b=10),
            yaxis_title="",
            xaxis_title="Units sold"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.subheader("Latest Inventory Snapshot")

    inv = latest[
        [
            "product",
            "stock_on_hand",
            "lead_time_days",
            "unit_cost"
        ]
    ].copy()

    inv["inventory_value"] = (
        inv["stock_on_hand"]
        * inv["unit_cost"]
    )

    st.dataframe(
        inv.rename(
            columns={
                "product": "Product",
                "stock_on_hand": "On-hand units",
                "lead_time_days": "Lead time (days)",
                "unit_cost": "Unit cost (₹)",
                "inventory_value": "Inventory value (₹)"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# TAB 2: DEMAND FORECAST
# --------------------------------------------------

with tab2:

    (
        p,
        daily,
        pred,
        avg,
        stock,
        lead,
        safety,
        rp,
        qty,
        cover,
        risk
    ) = product_insights(
        data,
        selected,
        horizon
    )

    st.subheader(
        f"Demand Forecast: {selected}"
    )

    future_dates = pd.date_range(
        daily.index.max() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    hist = pd.DataFrame({
        "date": daily.index,
        "units": daily.values,
        "type": "Historical"
    })

    fut = pd.DataFrame({
        "date": future_dates,
        "units": pred,
        "type": "Forecast"
    })

    chart = pd.concat(
        [hist.tail(60), fut],
        ignore_index=True
    )

    fig = px.line(
        chart,
        x="date",
        y="units",
        color="type",
        title=f"Historical Demand vs Next {horizon} Days"
    )

    fig.update_layout(
        height=390,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis_title="Date",
        yaxis_title="Units sold"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Forecast Demand",
        f"{int(np.ceil(pred.sum())):,} units"
    )

    m2.metric(
        "Average Daily Demand",
        f"{avg:.1f} units"
    )

    m3.metric(
        "Estimated Days of Stock Cover",
        "∞" if not np.isfinite(cover)
        else f"{cover:.1f} days"
    )


# --------------------------------------------------
# TAB 3: RISK AND ANOMALIES
# --------------------------------------------------

with tab3:

    st.subheader("Inventory Risk Assessment")

    rows = []

    for prod in products:

        (
            _,
            _,
            _,
            av,
            stck,
            ld,
            saf,
            reorder,
            q,
            days,
            r
        ) = product_insights(
            data,
            prod,
            horizon
        )

        rows.append({
            "Product": prod,
            "On-hand": int(stck),
            "Average Daily Demand": round(av, 1),
            "Lead Time": ld,
            "Reorder Point": int(np.ceil(reorder)),
            "Days of Cover": (
                round(days, 1)
                if np.isfinite(days)
                else 999
            ),
            "Risk": r
        })

    risk_df = pd.DataFrame(rows)

    risk_order = {
        "Critical": 0,
        "At risk": 1,
        "Healthy": 2
    }

    risk_df["_order"] = (
        risk_df["Risk"].map(risk_order)
    )

    risk_df = (
        risk_df.sort_values(
            ["_order", "Days of Cover"]
        )
        .drop(columns="_order")
    )

    st.dataframe(
        risk_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Risk estimates use average demand, demand variability "
        "and supplier lead time."
    )

    st.subheader("Unusual Demand Days")

    p = data[
        data["product"] == selected
    ].copy()

    daily_p = (
        p.groupby("date")["units_sold"]
        .sum()
        .sort_index()
    )

    rolling_mean = (
        daily_p.rolling(
            14,
            min_periods=7
        ).mean()
    )

    rolling_std = (
        daily_p.rolling(
            14,
            min_periods=7
        ).std().replace(0, np.nan)
    )

    z = (
        daily_p - rolling_mean
    ) / rolling_std

    anomalies = pd.DataFrame({
        "Date": daily_p.index,
        "Units Sold": daily_p.values,
        "Rolling Z-score": z.values
    })

    anomalies = anomalies[
        anomalies["Rolling Z-score"].abs() >= 2.0
    ].sort_values(
        "Date",
        ascending=False
    )

    if anomalies.empty:

        st.success(
            "No strong sales anomalies detected."
        )

    else:

        st.dataframe(
            anomalies.head(20),
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# TAB 4: RECOMMENDATIONS
# --------------------------------------------------

with tab4:

    st.subheader("Recommended Replenishment Actions")

    recs = []

    for prod in products:

        (
            _,
            _,
            _,
            av,
            stck,
            ld,
            saf,
            reorder,
            q,
            days,
            r
        ) = product_insights(
            data,
            prod,
            horizon
        )

        if r != "Healthy" or q > 0:

            recs.append({
                "Product": prod,
                "Risk": r,
                "Current Stock": int(stck),
                "Suggested Order": q,
                "Reason": (
                    f"{days:.1f} days of cover; "
                    f"lead time {ld} days"
                )
            })

    rec_df = pd.DataFrame(recs)

    if not rec_df.empty:

        rec_df = rec_df.sort_values(
            "Suggested Order",
            ascending=False
        )

        st.dataframe(
            rec_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No immediate replenishment action suggested."
        )

    st.markdown("### Decision Logic")

    st.write(
        "• Reorder Point = Average Daily Demand × Lead Time + Safety Stock"
    )

    st.write(
        "• Safety Stock = 1.65 × Demand Standard Deviation × √Lead Time"
    )

    st.write(
        "• Suggested Order = Target Stock − Current Stock"
    )

    st.warning(
        "Recommendations are estimates. Verify supplier constraints, "
        "minimum order quantities and promotions before purchasing."
    )

    # Optional Gemini AI integration

    if os.getenv("GEMINI_API_KEY"):

        if st.button("✨ Generate AI Business Summary"):

            try:

                from google import genai

                client = genai.Client(
                    api_key=os.getenv("GEMINI_API_KEY")
                )

                summary_data = (
                    rec_df.to_dict(orient="records")
                    if not rec_df.empty
                    else []
                )

                prompt = (
                    "Act as an inventory business analyst. "
                    "Explain these inventory recommendations. "
                    "Do not invent facts or change quantities. "
                    "Provide concise and actionable insights.\n"
                    + str(summary_data)
                )

                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )

                st.markdown(response.text)

            except Exception as e:

                st.error(
                    f"Gemini API error: {e}"
                )

    else:

        st.caption(
            "Gemini AI summaries are optional. "
            "Configure GEMINI_API_KEY to enable them."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "StockWise AI | AI-powered Inventory Intelligence "
    "| Hackathon Prototype"
)

st.caption(
    "Forecasts and recommendations are estimates, "
    "not guaranteed business outcomes."
)
