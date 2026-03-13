import io
import json
import os
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, cast

import pandas as pd
import plotly.express as px
import streamlit as st


try:
    import google.generativeai as genai
except Exception:
    genai = None


NUMERIC_HINTS = {
    "revenue": "avg_online_spend",
    "sales": "avg_online_spend",
    "spend": "avg_online_spend",
    "store spend": "avg_store_spend",
    "income": "monthly_income",
    "orders": "monthly_online_orders",
    "visits": "monthly_store_visits",
    "delivery": "avg_delivery_days",
    "trust": "online_payment_trust_score",
    "loyalty": "brand_loyalty_score",
}

AGG_HINTS = {
    "total": "sum",
    "sum": "sum",
    "average": "mean",
    "avg": "mean",
    "mean": "mean",
    "count": "count",
    "number": "count",
}

UNSUPPORTED_TERMS = {
    "q1": "The dataset has no quarter or date column.",
    "q2": "The dataset has no quarter or date column.",
    "q3": "The dataset has no quarter or date column.",
    "q4": "The dataset has no quarter or date column.",
    "month": "The dataset has no month column.",
    "monthly trend": "The dataset has no timestamp to build a trend line.",
    "region": "The dataset has no region column. Closest available segment is city_tier.",
    "state": "The dataset has no state column.",
    "product": "The dataset has no product/category dimension.",
}


@dataclass
class QueryPlan:
    title: str
    metric: str
    agg: str
    dimensions: List[str]
    top_n: Optional[int]
    filters: Dict[str, List[Any]]
    explanation: str


def clean_column_name(col: str) -> str:
    return re.sub(r"\s+", "_", col.strip().lower())


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if isinstance(converted, pd.Series) and converted.notna().mean() > 0.9:
            df[col] = converted

    return df


def parse_webarchive_embedded_csv(raw_text: str) -> Optional[pd.DataFrame]:
    if "<pre" not in raw_text or "</pre>" not in raw_text:
        return None

    pre_match = re.search(r"<pre[^>]*>(.*?)</pre>", raw_text, flags=re.IGNORECASE | re.DOTALL)
    if not pre_match:
        return None

    payload = pre_match.group(1)
    payload = payload.replace("\r", "\n")

    header_match = re.search(
        r"(age,monthly_income,daily_internet_hours,smartphone_usage_years,social_media_hours,"
        r"online_payment_trust_score,tech_savvy_score,monthly_online_orders,monthly_store_visits,"
        r"avg_online_spend,avg_store_spend,discount_sensitivity,return_frequency,avg_delivery_days,"
        r"delivery_fee_sensitivity,free_return_importance,product_availability_online,"
        r"impulse_buying_score,need_touch_feel_score,brand_loyalty_score,environmental_awareness,"
        r"time_pressure_level,gender,city_tier,shopping_preference)",
        payload,
        flags=re.IGNORECASE,
    )
    if not header_match:
        return None

    header = header_match.group(1)
    body = payload[header_match.end() :]

    row_pattern = re.compile(
        r"((?:-?\d+(?:\.\d+)?,){22})\s*(Male|Female|Other),\s*(Tier\s*[123]),\s*(Online|Store|Hybrid)",
        flags=re.IGNORECASE,
    )

    rows: List[str] = []
    for m in row_pattern.finditer(body):
        numeric_part = m.group(1)
        gender = m.group(2).title()
        tier = re.sub(r"\s+", " ", m.group(3)).title()
        pref = m.group(4).title()
        rows.append(f"{numeric_part}{gender},{tier},{pref}")

    if not rows:
        return None

    csv_text = header + "\n" + "\n".join(rows)
    parsed = pd.read_csv(io.StringIO(csv_text))
    return parsed


def load_dataframe_from_bytes(raw_bytes: bytes) -> pd.DataFrame:

    # First try standard CSV read.
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
        if df.shape[1] > 1:
            return prepare_dataframe(df)
    except Exception:
        pass

    # Fallback for webarchive-embedded CSV files.
    text = raw_bytes.decode("latin-1", errors="ignore")
    parsed = parse_webarchive_embedded_csv(text)
    if parsed is not None:
        return prepare_dataframe(parsed)

    # Last fallback: force read with Python engine.
    try:
        df = pd.read_csv(io.StringIO(text), engine="python")
        return prepare_dataframe(df)
    except Exception as exc:
        raise ValueError(f"Could not parse uploaded file as a usable CSV: {exc}")


def summarize_schema(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    return {
        "columns": df.columns.tolist(),
        "numeric": numeric_cols,
        "categorical": categorical_cols,
    }


def detect_unanswerable_terms(prompt: str) -> List[str]:
    p = prompt.lower()
    issues = []
    for term, reason in UNSUPPORTED_TERMS.items():
        if term in p:
            issues.append(f"'{term}': {reason}")
    return issues


def choose_metric(prompt: str, numeric_cols: List[str]) -> str:
    p = prompt.lower()
    for key, col in NUMERIC_HINTS.items():
        if key in p and col in numeric_cols:
            return col
    return numeric_cols[0]


def choose_agg(prompt: str) -> str:
    p = prompt.lower()
    for key, agg in AGG_HINTS.items():
        if key in p:
            return agg
    return "mean"


def choose_dimensions(prompt: str, schema: Dict[str, Any]) -> List[str]:
    p = prompt.lower().replace("-", " ")
    dims: List[str] = []
    for col in schema["categorical"] + schema["numeric"]:
        label = col.replace("_", " ")
        if label in p or col in p:
            dims.append(col)

    # Keep dimensions practical for aggregation.
    dims = [d for d in dims if d in schema["categorical"]]

    # Business-friendly defaults for this dataset.
    if not dims:
        if "gender" in schema["categorical"]:
            dims.append("gender")
    if "city tier" in p and "city_tier" in schema["categorical"] and "city_tier" not in dims:
        dims.append("city_tier")
    if "shopping preference" in p and "shopping_preference" in schema["categorical"] and "shopping_preference" not in dims:
        dims.append("shopping_preference")

    return dims[:2]


def extract_top_n(prompt: str) -> Optional[int]:
    m = re.search(r"top\s+(\d+)", prompt.lower())
    if m:
        return int(m.group(1))
    return None


def extract_filters(prompt: str, df: pd.DataFrame) -> Dict[str, List[Any]]:
    filters: Dict[str, List[Any]] = {}
    p = prompt.lower()

    for col in df.columns:
        unique_vals = df[col].dropna().unique().tolist()
        if len(unique_vals) > 30:
            continue
        matches = []
        for v in unique_vals:
            v_text = str(v).lower()
            if v_text and re.search(rf"\b{re.escape(v_text)}\b", p):
                matches.append(v)
        if matches:
            filters[col] = matches

    return filters


def gemini_plan(prompt: str, schema: Dict[str, Any]) -> Optional[QueryPlan]:
    api_key = st.secrets.get("GEMINI_API_KEY") if hasattr(st, "secrets") else None
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or genai is None:
        return None

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")

        system_prompt = {
            "task": "Convert business question into dashboard plan JSON.",
            "rules": [
                "Use only provided columns.",
                "If question needs missing columns, set explanation with limitation.",
                "Return only JSON object.",
            ],
            "schema": schema,
            "json_format": {
                "title": "string",
                "metric": "one numeric column",
                "agg": "sum|mean|count",
                "dimensions": ["zero to two categorical columns"],
                "top_n": "number or null",
                "filters": {"column": ["value"]},
                "explanation": "short text",
            },
        }

        response = model.generate_content(
            [json.dumps(system_prompt), f"User query: {prompt}"]
        )

        text = response.text.strip()
        text = re.sub(r"^```json|```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
        data = json.loads(text)

        return QueryPlan(
            title=data.get("title", "AI Dashboard"),
            metric=data["metric"],
            agg=data.get("agg", "mean"),
            dimensions=data.get("dimensions", []),
            top_n=data.get("top_n"),
            filters=data.get("filters", {}),
            explanation=data.get("explanation", "Generated by Gemini."),
        )
    except Exception:
        return None


def heuristic_plan(prompt: str, df: pd.DataFrame, schema: Dict[str, Any]) -> QueryPlan:
    numeric = schema["numeric"]
    metric = choose_metric(prompt, numeric)
    agg = choose_agg(prompt)
    dimensions = choose_dimensions(prompt, schema)
    top_n = extract_top_n(prompt)
    filters = extract_filters(prompt, df)

    return QueryPlan(
        title=f"Dashboard: {prompt[:80]}",
        metric=metric,
        agg=agg,
        dimensions=dimensions,
        top_n=top_n,
        filters=filters,
        explanation="Generated with heuristic planning.",
    )


def apply_filters(df: pd.DataFrame, filters: Dict[str, List[Any]]) -> pd.DataFrame:
    out = df.copy()
    for col, values in filters.items():
        if col in out.columns and values:
            out = out.loc[out[col].isin(values)].copy()
    return cast(pd.DataFrame, out)


def aggregate_data(df: pd.DataFrame, plan: QueryPlan) -> pd.DataFrame:
    if not plan.dimensions:
        metric_series = df[plan.metric]
        if plan.agg == "sum":
            value = metric_series.sum()
        elif plan.agg == "count":
            value = metric_series.count()
        else:
            value = metric_series.mean()
        return pd.DataFrame({"metric": [plan.metric], "value": [value]})

    grouped = df.groupby(plan.dimensions, dropna=False)[plan.metric]
    if plan.agg == "sum":
        result = grouped.sum().reset_index(name="value")
    elif plan.agg == "count":
        result = grouped.count().reset_index(name="value")
    else:
        result = grouped.mean().reset_index(name="value")

    result = result.sort_values("value", ascending=False)
    if plan.top_n:
        result = result.head(plan.top_n)
    return result


def generate_insights(agg_df: pd.DataFrame, plan: QueryPlan) -> List[str]:
    insights: List[str] = []
    if agg_df.empty or "value" not in agg_df.columns:
        return insights

    top_row = agg_df.iloc[0]
    bottom_row = agg_df.iloc[-1]
    top_val = float(top_row["value"])
    bottom_val = float(bottom_row["value"])

    if plan.dimensions:
        top_dim = ", ".join([f"{d}={top_row[d]}" for d in plan.dimensions])
        bottom_dim = ", ".join([f"{d}={bottom_row[d]}" for d in plan.dimensions])
        insights.append(f"Top segment: {top_dim} with {plan.agg} {plan.metric} = {top_val:,.2f}.")
        insights.append(f"Lowest segment: {bottom_dim} with value {bottom_val:,.2f}.")
        if bottom_val > 0:
            insights.append(f"Top-to-bottom ratio is {top_val / bottom_val:.2f}x.")
    else:
        insights.append(f"Overall {plan.agg} {plan.metric} is {top_val:,.2f}.")

    return insights


def render_charts(df: pd.DataFrame, plan: QueryPlan, title_prefix: str = "") -> None:
    agg_df = aggregate_data(df, plan)

    st.subheader(f"{title_prefix}{plan.title}")
    st.caption(plan.explanation)

    k1, k2, k3 = st.columns(3)
    with k1:
        st.metric("Rows in Scope", f"{len(df):,}")
    with k2:
        st.metric("Metric", plan.metric)
    with k3:
        st.metric("Aggregation", plan.agg.upper())

    insights = generate_insights(agg_df, plan)
    if insights:
        with st.expander("Auto Insights", expanded=True):
            for item in insights:
                st.write(f"- {item}")

    if not plan.dimensions:
        st.plotly_chart(
            px.bar(agg_df, x="metric", y="value", title="Single Metric Snapshot"),
            use_container_width=True,
        )
        return

    if len(plan.dimensions) == 1:
        d = plan.dimensions[0]
        c1, c2 = st.columns([2, 1])
        with c1:
            fig_bar = px.bar(
                agg_df,
                x=d,
                y="value",
                color=d,
                title=f"{plan.agg.upper()} of {plan.metric} by {d}",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        with c2:
            fig_pie = px.pie(
                agg_df,
                names=d,
                values="value",
                title=f"Share by {d}",
                hole=0.45,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    if len(plan.dimensions) == 2:
        x_dim, color_dim = plan.dimensions[0], plan.dimensions[1]
        fig = px.bar(
            agg_df,
            x=x_dim,
            y="value",
            color=color_dim,
            barmode="group",
            title=f"{plan.agg.upper()} of {plan.metric} by {x_dim} and {color_dim}",
        )
        st.plotly_chart(fig, use_container_width=True)

        pivot = agg_df.pivot(index=x_dim, columns=color_dim, values="value").fillna(0)
        heat = px.imshow(
            pivot,
            title=f"Heatmap: {plan.metric} intensity",
            labels={"x": color_dim, "y": x_dim, "color": "value"},
            aspect="auto",
        )
        st.plotly_chart(heat, use_container_width=True)

    if pd.api.types.is_numeric_dtype(df[plan.metric]):
        hist = px.histogram(df, x=plan.metric, nbins=25, title=f"Distribution of {plan.metric}")
        st.plotly_chart(hist, use_container_width=True)


def parse_follow_up_filter(prompt: str, df: pd.DataFrame) -> Dict[str, List[Any]]:
    return extract_filters(prompt, df)


def app_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Libre+Baskerville:wght@400;700&display=swap');

        .stApp {
            background: radial-gradient(1200px 600px at 10% -10%, #ffd8a8 0%, rgba(255,216,168,0.1) 40%, transparent 60%),
                        radial-gradient(900px 500px at 90% 10%, #b8f2e6 0%, rgba(184,242,230,0.12) 45%, transparent 65%),
                        linear-gradient(135deg, #f8f9fa 0%, #eef3f8 100%);
        }

        h1, h2, h3 {
            font-family: 'Libre Baskerville', serif !important;
            letter-spacing: 0.2px;
        }

        div, p, label, span {
            font-family: 'Space Grotesk', sans-serif !important;
        }

        .hero {
            padding: 1rem 1.2rem;
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid rgba(30, 41, 59, 0.1);
            border-radius: 14px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Conversational BI Dashboard", page_icon="📊", layout="wide")
    app_css()

    st.markdown('<div class="hero">', unsafe_allow_html=True)
    st.title("Conversational AI for Instant BI Dashboards")
    st.write(
        "Ask business questions in plain English. The app plans the analysis, selects charts, and renders an interactive dashboard in seconds."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.sidebar:
        st.header("Data Source")
        uploaded = st.file_uploader("Upload CSV", type=["csv"], help="Upload any CSV to make the app data-format agnostic.")

        st.header("LLM (Optional)")
        st.caption("Set GEMINI_API_KEY in environment or Streamlit secrets for Gemini planning.")

    if uploaded is None:
        bundled = pathlib.Path("Customer Behaviour (Online vs Offline).csv")
        if bundled.exists():
            raw_bytes = bundled.read_bytes()
            st.info("No upload detected. Using bundled dataset from workspace.")
        else:
            st.info("Upload a CSV file to begin.")
            return
    else:
        raw_bytes = uploaded.getvalue()

    try:
        df = load_dataframe_from_bytes(raw_bytes)
    except Exception as exc:
        st.error(str(exc))
        return

    schema = summarize_schema(df)

    st.success(f"Loaded dataset with {len(df):,} rows and {len(df.columns)} columns.")
    with st.expander("Schema Preview", expanded=False):
        st.write("Columns:", schema["columns"])
        st.write("Numeric:", schema["numeric"])
        st.write("Categorical:", schema["categorical"])
        st.dataframe(df.head(10), use_container_width=True)

    st.caption("Try one-click demo prompts")
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""

    d1, d2, d3 = st.columns(3)
    if d1.button("Demo 1: Spend by gender"):
        st.session_state["query_input"] = "Show average online spend by gender."
    if d2.button("Demo 2: Orders by tier and preference"):
        st.session_state["query_input"] = "Compare total monthly online orders by city tier and shopping preference."
    if d3.button("Demo 3: Top segments"):
        st.session_state["query_input"] = "Show top 5 segments by average store spend, broken down by gender and city tier."

    query = st.text_area(
        "Business Question",
        height=90,
        key="query_input",
        placeholder="Example: Compare average online spend by gender and city tier, and show top 5 segments.",
    )

    if st.button("Generate Dashboard", type="primary"):
        if not query.strip():
            st.warning("Please enter a business question.")
            return

        limitations = detect_unanswerable_terms(query)
        if limitations:
            st.warning("I found potential data gaps for your request:")
            for item in limitations:
                st.write(f"- {item}")

        with st.spinner("Planning analysis and building dashboard..."):
            plan = gemini_plan(query, schema)
            planner_source = "Gemini"
            if plan is None:
                plan = heuristic_plan(query, df, schema)
                planner_source = "Heuristic"

            # Guardrails against hallucinated columns.
            if plan.metric not in schema["numeric"]:
                plan.metric = schema["numeric"][0]
            plan.dimensions = [d for d in plan.dimensions if d in schema["categorical"]]
            plan.filters = {k: v for k, v in plan.filters.items() if k in df.columns}

            scoped_df = apply_filters(df, plan.filters)
            if len(scoped_df) == 0:
                st.error("Your filters returned no rows. Try a broader prompt.")
                return

            st.session_state["base_df"] = df
            st.session_state["last_plan"] = plan
            st.session_state["scoped_df"] = scoped_df
            st.session_state["planner_source"] = planner_source

        st.caption(f"Planner used: {st.session_state.get('planner_source', 'Heuristic')}")

        render_charts(scoped_df, plan)

    if "scoped_df" in st.session_state and "last_plan" in st.session_state:
        st.divider()
        st.subheader("Follow-up: Chat with this Dashboard")
        follow_up = st.text_input(
            "Ask follow-up (e.g., 'now only Female in Tier 1' or 'show top 3')",
            key="follow_up_input",
        )

        if st.button("Apply Follow-up"):
            base_df = st.session_state.get("base_df")
            last_plan: QueryPlan = st.session_state.get("last_plan")
            if base_df is None or last_plan is None:
                st.warning("Generate a dashboard first.")
                return

            follow_filters = parse_follow_up_filter(follow_up, base_df)
            top_n = extract_top_n(follow_up)
            if "reset" in follow_up.lower() or "clear" in follow_up.lower():
                last_plan.filters = {}
                st.info("Filters reset for this dashboard.")
            if top_n:
                last_plan.top_n = top_n

            if follow_filters:
                merged_filters = dict(last_plan.filters)
                merged_filters.update(follow_filters)
                last_plan.filters = merged_filters
            else:
                st.info("No explicit filter values detected. I kept previous filters.")

            new_df = apply_filters(base_df, last_plan.filters)
            if len(new_df) == 0:
                st.error("Follow-up filters returned no rows. Try a different filter.")
            else:
                st.session_state["scoped_df"] = new_df
                st.session_state["last_plan"] = last_plan
                render_charts(new_df, last_plan, title_prefix="Follow-up: ")


if __name__ == "__main__":
    main()
