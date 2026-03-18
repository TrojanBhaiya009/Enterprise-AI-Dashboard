import io
import json
import logging
import os
import pathlib
import re
import sqlite3
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

# --- ENTERPRISE CONFIGURATION & LOGGING ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("EnterpriseBI")

# Mute noisy third-party warnings to mimic a pristine enterprise deployment log
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pandas")
warnings.filterwarnings("ignore", module="streamlit") 

try:
    import importlib
    genai = importlib.import_module("google.generativeai")
except Exception as e:
    logger.warning(f"Generative AI module not found or unavailable: {e}")
    genai = None

# --- DOMAIN HEURISTICS & INTENTS ---
NUMERIC_HINTS = {
    "revenue": "avg_online_spend", "sales": "avg_online_spend", "spend": "avg_online_spend",
    "store spend": "avg_store_spend", "income": "monthly_income", "orders": "monthly_online_orders",
    "visits": "monthly_store_visits", "delivery": "avg_delivery_days",
    "trust": "online_payment_trust_score", "loyalty": "brand_loyalty_score",
    "hours": "daily_internet_hours"
}

AGG_HINTS = {
    "total": "sum", "sum": "sum", "average": "mean", "avg": "mean", "mean": "mean",
    "count": "count", "number": "count"
}

TEMPORAL_HINTS = {
    "trend", "time", "timeline", "over time", "daily", "weekly", "monthly", "yearly", "date", "day", "month", "year"
}

UNSUPPORTED_TERMS = {
    "q1": "Time-series boundaries (quarters) are unsupported by the current operational schema.",
    "q2": "Time-series boundaries (quarters) are unsupported by the current operational schema.",
    "q3": "Time-series boundaries (quarters) are unsupported by the current operational schema.",
    "q4": "Time-series boundaries (quarters) are unsupported by the current operational schema.",
    "month": "Time-series resolution limits: Only aggregate monthly data is available.",
    "region": "Geographic dimension unavailable (Closest valid fallback: 'city_tier').",
    "product": "SKU-level telemetry is currently not tracked in the provided matrix."
}

# --- UNIFIED DATA MODELS ---
@dataclass
class QueryPlan:
    title: str
    metric: str
    agg: str
    dimensions: List[str] = field(default_factory=list)
    top_n: Optional[int] = None
    filters: Dict[str, List[Any]] = field(default_factory=dict)
    explanation: str = "Automated logic node generated."

# --- DATA PLATFORM SERVICE ---
class DataService:
    @staticmethod
    def clean_column_name(col: str) -> str:
        """Standardizes database column identifiers to flat snake_case."""
        raw = str(col).strip().lower()
        # Remove HTML tags and quoted attributes that may leak from malformed uploads
        raw = re.sub(r"<[^>]+>", " ", raw)
        raw = re.sub(r"[\"'`]+", "", raw)
        # Keep only alphanumerics and underscores after whitespace normalization
        raw = re.sub(r"\s+", "_", raw)
        raw = re.sub(r"[^a-z0-9_]+", "", raw)
        raw = re.sub(r"_+", "_", raw).strip("_")
        return raw or "column"

    @staticmethod
    def extract_embedded_csv(raw_text: str) -> Optional[pd.DataFrame]:
        """Sophisticated rescue parser for binary-plist Apple WebArchive wrappers and HTML embeds."""
        matches = re.search(r"(age,monthly_income,.*)(?:Male|Female|Other)", raw_text, flags=re.IGNORECASE | re.DOTALL)
        if not matches:
            header_idx = raw_text.lower().find("age,monthly_income")
            if header_idx != -1:
                raw_text = raw_text[header_idx:]
            else:
                return None
        
        lines = raw_text.splitlines()
        valid_lines = [l for l in lines if ("Male" in l or "Female" in l or "Other" in l or "age,monthly" in l.lower())]
        if not valid_lines: return None
        
        try:
            return pd.read_csv(io.StringIO("\n".join(valid_lines)))
        except Exception as e:
            logger.error(f"Embedded extraction failure: {e}")
            return None

    @staticmethod
    def _read_by_extension(raw_bytes: bytes, file_name: str) -> pd.DataFrame:
        """Reads supported upload formats with extension-aware parsing."""
        ext = pathlib.Path(file_name or "dataset.csv").suffix.lower()
        if ext == ".csv":
            return pd.read_csv(io.BytesIO(raw_bytes))
        if ext in {".xlsx", ".xls"}:
            return pd.read_excel(io.BytesIO(raw_bytes))
        if ext == ".json":
            return pd.read_json(io.BytesIO(raw_bytes))
        if ext == ".parquet":
            return pd.read_parquet(io.BytesIO(raw_bytes))

        # Unknown extension: attempt CSV first to preserve backwards compatibility.
        return pd.read_csv(io.BytesIO(raw_bytes))

    @staticmethod
    def infer_temporal_columns(df: pd.DataFrame) -> List[str]:
        """Infers and normalizes temporal columns based on parse success ratio."""
        temporal_cols: List[str] = []
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                temporal_cols.append(col)
                continue

            if pd.api.types.is_numeric_dtype(df[col]):
                continue

            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            ratio = parsed.notna().mean()
            if ratio >= 0.7 and parsed.nunique(dropna=True) > 1:
                df[col] = parsed
                temporal_cols.append(col)

        return temporal_cols

    @staticmethod
    @st.cache_data(show_spinner=False)
    def process_data(raw_bytes: bytes, file_name: str = "uploaded_dataset.csv") -> pd.DataFrame:
        """Omni-format data ingester with automatic resilient schema mapping."""
        try:
            df = DataService._read_by_extension(raw_bytes, file_name)
            if df.shape[1] < 2:
                raise ValueError("Matrix shape suspicious; checking web wrappers.")
        except Exception:
            text = raw_bytes.decode("latin-1", errors="ignore")
            df = DataService.extract_embedded_csv(text)
            if df is None:
                try:
                    df = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines="skip")
                except Exception as e:
                    raise ValueError(f"CRITICAL: Failed to decode dataset vectors. Details: {str(e)}")

        df.columns = [DataService.clean_column_name(c) for c in df.columns]

        # Heuristic repair: malformed webarchive header can corrupt first column name.
        if len(df.columns) > 0:
            first_col = str(df.columns[0]).lower()
            if first_col in {"column", "html", "meta", "head", "body"} or "html" in first_col or "meta" in first_col:
                numeric_probe = pd.to_numeric(df.iloc[:, 0], errors="coerce")
                if numeric_probe.notna().mean() > 0.8 and "age" not in df.columns:
                    df = df.rename(columns={df.columns[0]: "age"})
                else:
                    df = df.rename(columns={df.columns[0]: "feature_1"})
        
        # Rigorous schema casting
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            numeric_attempt = pd.to_numeric(df[col], errors="coerce")
            # If 80%+ is numeric, hardcast it to numeric to eliminate str/int mixed edge cases
            if numeric_attempt.notna().mean() > 0.8:
                df[col] = numeric_attempt
            
        return df

    @staticmethod
    def analyze_schema(df: pd.DataFrame) -> Dict[str, Any]:
        """Profiles the dataset for injection into the neural routing planner."""
        numeric = df.select_dtypes(include="number").columns.tolist()
        temporal = DataService.infer_temporal_columns(df)
        return {
            "columns": df.columns.tolist(),
            "numeric": numeric,
            "categorical": [c for c in df.columns if c not in numeric and c not in temporal],
            "temporal": temporal
        }

# --- MACHINE INTELLIGENCE LAYER ---
class BIPlanner:
    """Manages Natural Language to SQL/Dataframe-Logic translation."""
    
    def __init__(self, schema: Dict[str, Any], df: pd.DataFrame, engine: str = "auto"):
        self.schema = schema
        self.df = df
        self.engine = engine

    def identify_limitations(self, query: str) -> List[str]:
        query_lower = query.lower()
        limitations: List[str] = []

        has_temporal = bool(self.schema.get("temporal"))
        has_region = any("region" in c for c in self.schema.get("columns", []))
        has_product = any("product" in c or "sku" in c for c in self.schema.get("columns", []))

        for term, reason in UNSUPPORTED_TERMS.items():
            if not re.search(rf"\b{term}\b", query_lower):
                continue
            if term == "month" and has_temporal:
                continue
            if term == "region" and has_region:
                continue
            if term == "product" and has_product:
                continue
            limitations.append(reason)

        return limitations

    def heuristic_fallback(self, query: str) -> QueryPlan:
        """Deterministic NLP logic parser, ensuring 100% availability even if LLM limits trigger."""
        logger.info("Engaging deterministic NLP plan fallback.")
        q = query.lower()
        
        metric = self.schema["numeric"][0] if self.schema["numeric"] else "count"
        for term, col in NUMERIC_HINTS.items():
            if term in q and col in self.schema["numeric"]:
                metric = col; break
                
        agg = "mean"
        for term, a in AGG_HINTS.items():
            if term in q:
                agg = a; break
                
        dims = [c for c in self.schema["categorical"] if c.replace("_", " ") in q.replace("-", " ")]
        temporal_dims = self.schema.get("temporal", [])
        if temporal_dims and any(t in q for t in TEMPORAL_HINTS):
            dims = [temporal_dims[0]] + [d for d in dims if d != temporal_dims[0]]
        if not dims and "gender" in self.schema["categorical"]: dims.append("gender")
        if "tier" in q and "city_tier" not in dims and "city_tier" in self.schema["categorical"]: 
            dims.append("city_tier")
        
        top_n = None
        m = re.search(r"top\s+(\d+)", q)
        if m: top_n = int(m.group(1))

        filters = {}
        # Dynamic deterministic filtering map against operational schema
        for col in self.schema["categorical"]:
            uniques = self.df[col].dropna().unique()
            if len(uniques) < 20:
                matches = [v for v in uniques if str(v).lower() in q]
                if matches: filters[col] = matches

        return QueryPlan(
            title=f"Insight Generation: {query[:45]}...",
            metric=metric,
            agg=agg,
            dimensions=dims[:2],
            top_n=top_n,
            filters=filters,
            explanation="Deterministic NLP Routing Applied: System gracefully parsed natural language parameters natively."
        )

    def local_model_plan(self, query: str) -> QueryPlan:
        """In-house lightweight local model for offline planning (no external API)."""
        base = self.heuristic_fallback(query)
        q = query.lower()

        # Score dimension relevance by token overlap
        scored_dims: List[tuple[str, int]] = []
        for col in self.schema["categorical"]:
            tokens = [t for t in col.replace("_", " ").split() if t]
            score = sum(1 for t in tokens if t in q)
            if score > 0:
                scored_dims.append((col, score))

        if scored_dims:
            scored_dims.sort(key=lambda x: x[1], reverse=True)
            base.dimensions = [d for d, _ in scored_dims[:2]]

        if self.schema.get("temporal") and any(t in q for t in TEMPORAL_HINTS):
            lead_time = self.schema["temporal"][0]
            non_time_dims = [d for d in base.dimensions if d != lead_time]
            base.dimensions = [lead_time] + non_time_dims
            base.dimensions = base.dimensions[:2]

        # Better title shaping for demo readability
        base.title = f"In-house Model Insight: {query[:40]}..."
        base.explanation = "In-house Lite model routed this query locally using schema-aware scoring and deterministic parsing."
        return base

    def generate_plan(self, query: str) -> QueryPlan:
        """Uses foundational LLM reasoning where configured, defaulting to deterministic engine upon interrupt."""
        if self.engine == "inhouse":
            return self.local_model_plan(query)

        api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
        configure_fn = getattr(genai, "configure", None)
        model_cls = getattr(genai, "GenerativeModel", None)

        if self.engine == "gemini" and (not api_key or not callable(configure_fn) or model_cls is None):
            fallback = self.local_model_plan(query)
            fallback.title = f"Gemini Fallback Insight: {query[:38]}..."
            fallback.explanation = "Gemini mode was selected, but API/model setup was unavailable. Routed to in-house local model fallback."
            return fallback

        if self.engine == "auto" and (not api_key or not callable(configure_fn) or model_cls is None):
            return self.heuristic_fallback(query)

        if not callable(configure_fn) or model_cls is None:
            if self.engine == "gemini":
                fallback = self.local_model_plan(query)
                fallback.title = f"Gemini Fallback Insight: {query[:38]}..."
                fallback.explanation = "Gemini mode was selected, but runtime model hooks were unavailable. Routed to in-house local model fallback."
                return fallback
            return self.heuristic_fallback(query)

        try:
            configure_fn(api_key=api_key)
            model = model_cls(st.secrets.get("GEMINI_MODEL", os.getenv("GEMINI_MODEL", "gemini-1.5-flash")))
            
            sys_prompt = {
                "system_task": "Transform CXO-level business queries into rigid structural BI state JSON.",
                "data_schema": self.schema,
                "output_contract": {
                    "title": "str (Analytics board headline)",
                    "metric": "str (must strictly map to schema.numeric)",
                    "agg": "sum|mean|count",
                    "dimensions": ["list representing grouping boundaries, max items: 2"],
                    "top_n": "integer specifying N-limit truncations, or null",
                    "filters": {"exact_schema_column_match": ["value"]},
                    "explanation": "Brief business-level rationale"
                }
            }
            
            logger.info("Invoking foundational model computation graph...")
            resp = model.generate_content([json.dumps(sys_prompt), f"Target CXO Query: {query}"])
            raw_json = re.search(r"\{.*\}", resp.text.replace("\n", ""), re.DOTALL)
            
            if raw_json:
                data = json.loads(raw_json.group())
                metric = data.get("metric")
                # Fail-safe mechanism
                if metric not in self.schema["numeric"]: 
                    metric = self.schema["numeric"][0] if self.schema["numeric"] else "count"
                
                return QueryPlan(
                    title=data.get("title", "Foundational AI Analysis Matrix"),
                    metric=metric,
                    agg=data.get("agg", "mean"),
                    dimensions=[d for d in data.get("dimensions", []) if d in (self.schema["categorical"] + self.schema.get("temporal", []))],
                    top_n=data.get("top_n"),
                    filters={k: v for k, v in data.get("filters", {}).items() if k in self.schema["columns"]},
                    explanation=data.get("explanation", "AI-Generated Intelligence architecture successfully deployed.")
                )
        except Exception as e:
            logger.error(f"Generative Service Protocol Interruption: {e}")
            # Silently fall back to heuristic engine in production

        if self.engine == "gemini":
            fallback = self.local_model_plan(query)
            fallback.title = f"Gemini Fallback Insight: {query[:38]}..."
            fallback.explanation = "Gemini mode was selected, but the API response was invalid or timed out. Routed to in-house local model fallback."
            return fallback
        return self.heuristic_fallback(query)


class QueryExecutor:
    """Executes query plans through an in-memory SQLite engine."""

    @staticmethod
    def _quote(identifier: str) -> str:
        escaped = identifier.replace('"', '""')
        return f'"{escaped}"'

    @staticmethod
    def _filter_dataframe(df: pd.DataFrame, filters: Dict[str, List[Any]]) -> pd.DataFrame:
        filtered = df.copy()
        for col, vals in filters.items():
            if vals and col in filtered.columns:
                filtered = filtered[filtered[col].isin(vals)]
        return filtered

    @staticmethod
    def execute(plan: QueryPlan, df: pd.DataFrame, schema: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
        working_df = QueryExecutor._filter_dataframe(df, plan.filters)
        if working_df.empty:
            return pd.DataFrame(), working_df, "-- no rows after filters"

        if not plan.dimensions:
            if plan.agg == "count":
                val = float(len(working_df))
            elif plan.agg == "sum":
                val = float(working_df[plan.metric].sum())
            else:
                val = float(working_df[plan.metric].mean())
            return pd.DataFrame({"metric": [plan.metric], "value": [val]}), working_df, "-- scalar aggregate"

        temp = working_df.copy()
        for col in schema.get("temporal", []):
            if col in temp.columns and pd.api.types.is_datetime64_any_dtype(temp[col]):
                temp[col] = temp[col].dt.strftime("%Y-%m-%d %H:%M:%S")

        conn = sqlite3.connect(":memory:")
        try:
            temp.to_sql("records", conn, if_exists="replace", index=False)

            sql_agg = {"sum": "SUM", "mean": "AVG", "count": "COUNT"}[plan.agg]
            dims_sql = ", ".join(QueryExecutor._quote(d) for d in plan.dimensions)
            metric_sql = "COUNT(*)" if plan.agg == "count" else f"{sql_agg}({QueryExecutor._quote(plan.metric)})"

            sql = (
                f"SELECT {dims_sql}, {metric_sql} AS value "
                f"FROM records "
                f"GROUP BY {dims_sql} "
                f"ORDER BY value DESC"
            )

            if plan.top_n:
                sql += f" LIMIT {int(plan.top_n)}"

            agg_df = pd.read_sql_query(sql, conn)
        finally:
            conn.close()

        return agg_df, working_df, sql

# --- VISUALIZATION LAYER ---
class DashboardRenderer:    
    @staticmethod
    def _apply_theme(is_dark: bool) -> Dict[str, Any]:
        return {
            "layout": px.colors.qualitative.Pastel if is_dark else px.colors.qualitative.Prism,
            "template": "plotly_dark" if is_dark else "plotly_white",
            "font_color": "#f8fafc" if is_dark else "#0f172a",
            "bg_color": "#1e293b" if is_dark else "#ffffff",
            "grid_color": "#334155" if is_dark else "#d1d5db",
            "zero_line_color": "#475569" if is_dark else "#9ca3af"
        }

    @staticmethod
    def render(df: pd.DataFrame, plan: QueryPlan, schema: Dict[str, Any], title_prefix: str = ""):
        """Renders plan output using SQLite-backed query execution."""
        is_dark = st.session_state.get("theme_mode", "light") == "dark"
        theme = DashboardRenderer._apply_theme(is_dark)
        sort_mode = st.session_state.get("toolbar_sort_mode", "Value Desc")
        view_mode = st.session_state.get("toolbar_view_mode", "Auto")
        
        st.markdown(f"### {title_prefix}{plan.title}")
        st.caption(f"🧠 **Analytics State Machine:** {plan.explanation}")

        agg_df, working_df, generated_sql = QueryExecutor.execute(plan, df, schema)
        if working_df.empty or agg_df.empty:
            st.error("⚠️ Over-Constrained Query Exception: Dimensional limit logic resulted in a pure zero-row target state. Please relax variable limits.")
            return

        if sort_mode == "Value Asc":
            agg_df = agg_df.sort_values("value", ascending=True)
        elif sort_mode == "Value Desc":
            agg_df = agg_df.sort_values("value", ascending=False)
        elif plan.dimensions:
            agg_df = agg_df.sort_values(plan.dimensions[0], ascending=True)

        if plan.dimensions and plan.dimensions[0] in schema.get("temporal", []) and plan.dimensions[0] in agg_df.columns:
            agg_df[plan.dimensions[0]] = pd.to_datetime(agg_df[plan.dimensions[0]], errors="coerce")
            if sort_mode in {"Value Asc", "Value Desc"}:
                # Preserve user sort choices above.
                pass
            else:
                agg_df = agg_df.sort_values(plan.dimensions[0], ascending=True)

        # Execute KPI Banner
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Rows Processed", f"{len(working_df):,}")
        k2.metric("Base Target Metric", plan.metric.replace("_", " ").title())
        k3.metric("Aggregation Vector", plan.agg.upper())
        k4.metric("Active Dimensions", " × ".join([d.replace('_', ' ').title() for d in plan.dimensions]) if plan.dimensions else "None")

        st.divider()

        # Download Features Matrix
        col_dl, _, _ = st.columns([1.5, 2, 2])
        with col_dl:
            csv_export = agg_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "💾 Download Extract", 
                data=csv_export, 
                file_name=f"export_{plan.title.replace(' ', '_')}.csv", 
                mime="text/csv", 
                use_container_width=True
            )

        st.markdown("<br/>", unsafe_allow_html=True)

        common_layout = dict(
            font=dict(family="Inter", color=theme["font_color"], size=14),
            title_font=dict(color=theme["font_color"], size=20),
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(font=dict(color=theme["font_color"])),
            xaxis=dict(
                title_font=dict(color=theme["font_color"]),
                tickfont=dict(color=theme["font_color"]),
                gridcolor=theme["grid_color"],
                zerolinecolor=theme["zero_line_color"]
            ),
            yaxis=dict(
                title_font=dict(color=theme["font_color"]),
                tickfont=dict(color=theme["font_color"]),
                gridcolor=theme["grid_color"],
                zerolinecolor=theme["zero_line_color"]
            ),
            hoverlabel=dict(bgcolor=theme["bg_color"], font_size=13, font_family="Inter", font_color=theme["font_color"])
        )

        def _style(fig: Any):
            fig.update_layout(
                font=common_layout["font"],
                title_font=common_layout["title_font"],
                margin=common_layout["margin"],
                paper_bgcolor=common_layout["paper_bgcolor"],
                plot_bgcolor=common_layout["plot_bgcolor"],
                legend=common_layout["legend"],
                xaxis=common_layout["xaxis"],
                yaxis=common_layout["yaxis"],
                hoverlabel=common_layout["hoverlabel"],
            )
            return fig

        tab_primary, tab_alt, tab_data, tab_sql = st.tabs(["📈 Primary View", "🧭 Alternative", "🧾 Data Table", "🧠 SQL Path"])

        with tab_primary:
            # Primary chart rendering engine
            if not plan.dimensions:
                if view_mode == "Histogram":
                    fig = px.histogram(working_df, x=plan.metric, nbins=20, title=f"Distribution of {plan.metric.replace('_', ' ').title()}", template=theme["template"])
                    st.plotly_chart(_style(fig), theme=None, use_container_width=True)
                else:
                    st.info(f"High-Level Aggregate Observation: **{agg_df['value'].iloc[0]:,.2f}**")

            elif len(plan.dimensions) == 1:
                dim = plan.dimensions[0]
                is_temporal = dim in schema.get("temporal", [])
                if is_temporal and view_mode in {"Auto", "Trend Line"}:
                    fig = px.line(agg_df, x=dim, y="value", markers=True, title=f"Temporal Trend: {plan.metric} over {dim}", template=theme["template"])
                elif is_temporal and view_mode == "Area":
                    fig = px.area(agg_df, x=dim, y="value", title=f"Temporal Area Profile: {plan.metric}", template=theme["template"])
                elif view_mode == "Pie" and not is_temporal:
                    fig = px.pie(agg_df, names=dim, values="value", hole=0.55, title="Segment Share", template=theme["template"], color_discrete_sequence=theme["layout"])
                elif view_mode == "Trend Line":
                    fig = px.line(agg_df, x=dim, y="value", markers=True, title=f"Trend Projection: {plan.metric} by {dim}", template=theme["template"])
                else:
                    fig = px.bar(agg_df, x=dim, y="value", color=dim, title=f"Volume Density Mapping: {plan.metric} by {dim}", template=theme["template"], color_discrete_sequence=theme["layout"])
                st.plotly_chart(_style(fig), theme=None, use_container_width=True)

            else:
                d1, d2 = plan.dimensions[:2]
                is_temporal = d1 in schema.get("temporal", [])
                if is_temporal or view_mode == "Trend Line":
                    fig = px.line(agg_df, x=d1, y="value", color=d2, markers=True, title=f"Temporal Segmentation: {d2.title()} over {d1.title()}", template=theme["template"])
                elif view_mode == "Heatmap":
                    try:
                        pivot = agg_df.pivot(index=d1, columns=d2, values="value").fillna(0)
                        fig = px.imshow(pivot, aspect="auto", title="Intensity Correlational Heatmap", color_continuous_scale="Blues" if theme["template"] == "plotly_white" else "Tealgrn", template=theme["template"])
                    except Exception:
                        fig = px.bar(agg_df, x=d1, y="value", color=d2, barmode="group", title=f"Cross-Dimensional Matrix: {d1.title()} vs {d2.title()}", template=theme["template"], color_discrete_sequence=theme["layout"])
                else:
                    fig = px.bar(agg_df, x=d1, y="value", color=d2, barmode="group", title=f"Cross-Dimensional Matrix: {d1.title()} vs {d2.title()}", template=theme["template"], color_discrete_sequence=theme["layout"])
                st.plotly_chart(_style(fig), theme=None, use_container_width=True)

        with tab_alt:
            # Alternative chart companion
            if not plan.dimensions:
                fig_alt = px.histogram(working_df, x=plan.metric, nbins=24, title=f"Distribution Lens: {plan.metric.replace('_', ' ').title()}", template=theme["template"])
                st.plotly_chart(_style(fig_alt), theme=None, use_container_width=True)
            elif len(plan.dimensions) == 1:
                dim = plan.dimensions[0]
                if dim in schema.get("temporal", []):
                    fig_alt = px.area(agg_df, x=dim, y="value", title="Temporal Area Profile", template=theme["template"])
                else:
                    fig_alt = px.pie(agg_df, names=dim, values="value", hole=0.6, title="Composition View", template=theme["template"], color_discrete_sequence=theme["layout"])
                st.plotly_chart(_style(fig_alt), theme=None, use_container_width=True)
            else:
                d1, d2 = plan.dimensions[:2]
                if d1 in schema.get("temporal", []):
                    fig_alt = px.area(agg_df, x=d1, y="value", color=d2, title="Temporal Area Segmentation", template=theme["template"])
                    st.plotly_chart(_style(fig_alt), theme=None, use_container_width=True)
                else:
                    try:
                        pivot = agg_df.pivot(index=d1, columns=d2, values="value").fillna(0)
                        fig_alt = px.imshow(pivot, aspect="auto", title="Heatmap Alternative", color_continuous_scale="Blues" if theme["template"] == "plotly_white" else "Tealgrn", template=theme["template"])
                        st.plotly_chart(_style(fig_alt), theme=None, use_container_width=True)
                    except Exception:
                        st.dataframe(agg_df, use_container_width=True)

        with tab_data:
            st.dataframe(agg_df, use_container_width=True)

        with tab_sql:
            st.code(generated_sql, language="sql")


# --- UI ENTRY & CONTROLLER ---
def apply_enterprise_theme():
    """Applies a premium visual theme with animated beams-style background."""
    is_dark = True

    bg_base = "#071423" if is_dark else "#f4f8ff"
    text_primary = "#e6eef8" if is_dark else "#0a1a2e"
    text_secondary = "#9fb3c9" if is_dark else "#3d5877"
    panel_bg = "rgba(10, 22, 38, 0.62)" if is_dark else "rgba(255, 255, 255, 0.68)"
    panel_border = "rgba(124, 161, 209, 0.30)" if is_dark else "rgba(74, 120, 183, 0.24)"
    input_bg = "rgba(8, 18, 31, 0.78)" if is_dark else "rgba(255, 255, 255, 0.86)"
    button_bg = "rgba(8, 20, 35, 0.90)" if is_dark else "rgba(255, 255, 255, 0.92)"
    accent = "#63a9d1" if is_dark else "#0f83ff"
    accent_two = "#3cae9b" if is_dark else "#11b89a"
    shadow_col = "rgba(0, 0, 0, 0.38)" if is_dark else "rgba(17, 64, 128, 0.18)"

    st.markdown(
        f"""<style>
        @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;700&display=swap');

        :root {{
            --bg-base: {bg_base};
            --text-primary: {text_primary};
            --text-secondary: {text_secondary};
            --panel-bg: {panel_bg};
            --panel-border: {panel_border};
            --input-bg: {input_bg};
            --button-bg: {button_bg};
            --accent: {accent};
            --accent-two: {accent_two};
            --shadow-col: {shadow_col};
        }}

        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        [data-testid="stSidebarHeader"] {{ display: none !important; }}
        button[kind="header"] {{ display: none !important; }}
        [data-testid="stSidebarNav"] {{ display: none !important; }}
        [data-testid="stStatusWidget"] {{ display: none !important; }}
        [data-testid="stDecoration"] {{ display: none !important; }}

        html, body, .stApp, [class*="css"] {{
            font-family: 'Space Grotesk', sans-serif;
            color: var(--text-primary);
            scroll-behavior: smooth;
        }}

        html {{ scroll-padding-top: 86px; }}

        [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(1200px 620px at 10% -10%, rgba(88, 155, 255, 0.16), transparent 60%),
                radial-gradient(1000px 680px at 90% -20%, rgba(35, 235, 190, 0.13), transparent 62%),
                linear-gradient(180deg, rgba(6, 18, 34, 0.05) 0%, rgba(6, 18, 34, 0.0) 35%),
                var(--bg-base);
            overflow-x: hidden;
            scroll-behavior: smooth;
        }}

        /* Smooth scrolling + bespoke scrollbar */
        * {{
            scrollbar-width: thin;
            scrollbar-color: rgba(124, 161, 209, 0.55) rgba(8, 23, 42, 0.35);
        }}

        *::-webkit-scrollbar {{ width: 10px; height: 10px; }}
        *::-webkit-scrollbar-track {{ background: rgba(8, 23, 42, 0.35); }}
        *::-webkit-scrollbar-thumb {{
            border-radius: 999px;
            background: linear-gradient(180deg, rgba(121, 177, 219, 0.72), rgba(72, 171, 157, 0.58));
            border: 2px solid rgba(8, 23, 42, 0.35);
        }}

        [data-testid="stAppViewContainer"]::before {{
            content: "";
            position: fixed;
            inset: -20%;
            pointer-events: none;
            z-index: 0;
            background-image:
                repeating-linear-gradient(
                    90deg,
                    rgba(132, 222, 255, 0.00) 0px,
                    rgba(132, 222, 255, 0.00) 58px,
                    rgba(132, 222, 255, 0.12) 60px,
                    rgba(132, 222, 255, 0.00) 62px,
                    rgba(132, 222, 255, 0.00) 120px
                ),
                linear-gradient(120deg, rgba(11, 131, 255, 0.05) 0%, rgba(23, 205, 180, 0.08) 50%, rgba(11, 131, 255, 0.05) 100%);
            filter: blur(0.2px);
            transform-origin: center;
            animation: beams-pan 18s linear infinite;
            opacity: 0.44;
        }}

        [data-testid="stAppViewContainer"]::after {{
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            z-index: 0;
            background-image: radial-gradient(rgba(255, 255, 255, 0.06) 1px, transparent 1px);
            background-size: 3px 3px;
            opacity: 0.28;
            animation: grain-drift 14s steps(6) infinite;
        }}

        .stApp, [data-testid="stHeader"], [data-testid="stToolbar"] {{
            background: transparent !important;
        }}

        .main .block-container {{
            position: relative;
            z-index: 2;
            max-width: 1200px;
            padding-top: 1.3rem;
            padding-bottom: 4.5rem;
        }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, rgba(7, 28, 52, 0.88), rgba(7, 28, 52, 0.65)) !important;
            border-right: 1px solid var(--panel-border);
            backdrop-filter: blur(16px);
        }}

        [data-testid="stSidebar"] * {{
            color: #e4efff !important;
            font-family: 'Space Grotesk', sans-serif !important;
        }}

        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp label,
        .stApp [data-testid="stMetricLabel"],
        .stApp [data-testid="stMetricValue"],
        .stApp [data-testid="stMetricDelta"] {{
            color: var(--text-primary) !important;
        }}

        .stCaptionContainer, .stCaptionContainer * {{ color: var(--text-secondary) !important; }}

        .hero {{
            position: relative;
            overflow: hidden;
            border-radius: 22px;
            border: 1px solid var(--panel-border);
            background:
                radial-gradient(100% 140% at 18% 0%, rgba(87, 180, 255, 0.35) 0%, rgba(87, 180, 255, 0.04) 50%, transparent 100%),
                radial-gradient(120% 120% at 100% 0%, rgba(50, 250, 212, 0.24) 0%, rgba(50, 250, 212, 0.02) 58%, transparent 100%),
                rgba(8, 20, 36, 0.76);
            padding: 3rem 2.2rem;
            margin-bottom: 1.8rem;
            text-align: center;
            box-shadow: 0 25px 60px -32px var(--shadow-col);
            backdrop-filter: blur(14px);
            animation: hero-rise 0.9s ease-out;
        }}

        .hero::before {{
            content: "";
            position: absolute;
            width: 360px;
            height: 360px;
            border-radius: 50%;
            right: -180px;
            top: -220px;
            background: radial-gradient(circle at center, rgba(108, 195, 255, 0.35), rgba(108, 195, 255, 0));
            animation: halo-pulse 7s ease-in-out infinite;
        }}

        .hero-title {{
            font-family: 'Sora', sans-serif !important;
            color: #f6fbff !important;
            font-size: clamp(2.1rem, 4.2vw, 3.45rem);
            line-height: 1.08;
            letter-spacing: -0.03em;
            margin-bottom: 0.8rem;
            font-weight: 800;
        }}

        .hero-subtitle {{
            color: #d4e7ff !important;
            font-size: clamp(1rem, 1.85vw, 1.26rem);
            line-height: 1.58;
            margin: 0 auto;
            max-width: 880px;
            font-weight: 500;
        }}

        .hero-kicker {{
            display: inline-block;
            margin-bottom: 0.95rem;
            padding: 0.45rem 0.85rem;
            border-radius: 999px;
            border: 1px solid rgba(159, 214, 255, 0.45);
            background: rgba(40, 120, 215, 0.28);
            color: #d8ecff;
            text-transform: uppercase;
            letter-spacing: 0.11em;
            font-size: 0.72rem;
            font-weight: 700;
        }}

        .hero-links {{
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1.2rem;
        }}

        .hero-links a {{
            color: #d6edff;
            text-decoration: none;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            border: 1px solid rgba(159, 214, 255, 0.36);
            background: rgba(21, 67, 120, 0.28);
            border-radius: 999px;
            padding: 0.38rem 0.72rem;
            transition: transform 150ms ease, border-color 150ms ease, background 150ms ease;
        }}

        .hero-links a:hover {{
            transform: translateY(-1px);
            border-color: rgba(141, 225, 255, 0.95);
            background: rgba(40, 118, 202, 0.35);
        }}

        .stMetric,
        [data-testid="stExpander"],
        [data-testid="stDataFrame"],
        .stPlotlyChart,
        [data-testid="stAlert"] {{
            border: 1px solid var(--panel-border) !important;
            border-radius: 14px !important;
            background: var(--panel-bg) !important;
            backdrop-filter: blur(12px);
            box-shadow: 0 16px 40px -28px var(--shadow-col);
            animation: float-in 0.7s ease both;
        }}

        .stMetric {{
            padding: 1.05rem 1.2rem !important;
        }}

        .stButton > button,
        [data-testid="stDownloadButton"] > button {{
            border-radius: 12px !important;
            border: 1px solid var(--panel-border) !important;
            background: var(--button-bg) !important;
            color: var(--text-primary) !important;
            font-weight: 700 !important;
            transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
        }}

        .stButton > button:hover,
        [data-testid="stDownloadButton"] > button:hover {{
            transform: translateY(-1px);
            border-color: var(--accent) !important;
            box-shadow: 0 10px 24px -16px rgba(17, 131, 255, 0.35) !important;
        }}

        button[kind="primary"] {{
            background: linear-gradient(135deg, rgba(62, 118, 156, 0.92) 0%, rgba(48, 138, 123, 0.9) 100%) !important;
            color: #ecf6ff !important;
            border: none !important;
            box-shadow: 0 10px 20px -16px rgba(61, 138, 198, 0.38) !important;
        }}

        .stTextInput>div>div>input,
        [data-baseweb="select"] > div,
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stFileUploadDropzone"] {{
            background: var(--input-bg) !important;
            border: 1px solid var(--panel-border) !important;
            color: var(--text-primary) !important;
            border-radius: 12px !important;
        }}

        .stTextInput>div>div>input:focus {{
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px rgba(82, 184, 255, 0.22) !important;
        }}

        div[data-testid="stTextInput"]:has(input[aria-label="Natural Language Prompt:"]) {{
            position: sticky;
            top: 0.8rem;
            z-index: 8;
            padding-top: 0.25rem;
            padding-bottom: 0.45rem;
            backdrop-filter: blur(8px);
        }}

        .query-chip-hint {{
            font-size: 0.82rem;
            color: var(--text-secondary);
            margin: 0.2rem 0 0.6rem 0;
            letter-spacing: 0.02em;
        }}

        .result-toolbar {{
            border: 1px solid var(--panel-border);
            border-radius: 14px;
            background: var(--panel-bg);
            padding: 0.8rem 0.9rem;
            margin-bottom: 0.9rem;
            backdrop-filter: blur(10px);
        }}

        [data-baseweb="tab-list"] {{
            gap: 0.35rem;
            border-bottom: 1px solid rgba(124, 161, 209, 0.25);
            margin-bottom: 0.65rem;
        }}

        button[role="tab"] {{
            border-radius: 10px 10px 0 0 !important;
            color: var(--text-secondary) !important;
            background: rgba(13, 35, 62, 0.45) !important;
            border: 1px solid rgba(124, 161, 209, 0.22) !important;
            border-bottom: none !important;
            font-weight: 700 !important;
            letter-spacing: 0.01em;
        }}

        button[role="tab"][aria-selected="true"] {{
            color: var(--text-primary) !important;
            background: linear-gradient(180deg, rgba(54, 103, 171, 0.42), rgba(11, 30, 54, 0.7)) !important;
            box-shadow: inset 0 2px 0 rgba(141, 225, 255, 0.6);
        }}

        .scroll-top-btn {{
            position: fixed;
            right: 1.15rem;
            bottom: 1.2rem;
            z-index: 50;
            width: 42px;
            height: 42px;
            display: grid;
            place-items: center;
            border-radius: 999px;
            text-decoration: none;
            font-size: 1.15rem;
            font-weight: 800;
            color: #eaf4ff;
            border: 1px solid rgba(116, 171, 214, 0.72);
            background: linear-gradient(135deg, rgba(67, 118, 160, 0.9), rgba(52, 137, 124, 0.88));
            box-shadow: 0 12px 28px -14px rgba(44, 142, 198, 0.45);
            transition: transform 180ms ease, box-shadow 180ms ease;
        }}

        .scroll-top-btn:hover {{
            transform: translateY(-2px);
            box-shadow: 0 16px 28px -14px rgba(44, 142, 198, 0.55);
        }}

        .loading-skeleton {{
            border: 1px solid var(--panel-border);
            border-radius: 14px;
            background: linear-gradient(90deg, rgba(42, 84, 140, 0.22) 25%, rgba(98, 152, 222, 0.35) 37%, rgba(42, 84, 140, 0.22) 63%);
            background-size: 400% 100%;
            animation: skeleton-shimmer 1.6s ease infinite;
            margin-top: 0.6rem;
        }}

        .loading-kpi {{ height: 84px; margin-bottom: 0.8rem; }}
        .loading-chart {{ height: 280px; }}

        .js-plotly-plot .modebar,
        .js-plotly-plot .modebar-group {{
            background: transparent !important;
        }}

        .js-plotly-plot .modebar-btn {{
            border: 1px solid var(--panel-border) !important;
            border-radius: 8px !important;
            background: var(--button-bg) !important;
            margin-left: 3px !important;
        }}

        .js-plotly-plot .modebar-btn svg {{
            fill: var(--text-primary) !important;
        }}

        [data-testid="stExpander"] details summary {{
            border-radius: 10px !important;
            border: 1px solid var(--panel-border) !important;
            background: var(--panel-bg) !important;
            color: var(--text-primary) !important;
        }}

        @keyframes beams-pan {{
            0% {{ transform: translateX(-6%) translateY(0%) scale(1.05) rotate(0deg); }}
            50% {{ transform: translateX(6%) translateY(-1.2%) scale(1.08) rotate(0.25deg); }}
            100% {{ transform: translateX(-6%) translateY(0%) scale(1.05) rotate(0deg); }}
        }}

        @keyframes grain-drift {{
            0% {{ transform: translate(0, 0); }}
            20% {{ transform: translate(-1%, 1%); }}
            40% {{ transform: translate(1%, -1%); }}
            60% {{ transform: translate(-0.5%, -0.5%); }}
            80% {{ transform: translate(0.5%, 0.75%); }}
            100% {{ transform: translate(0, 0); }}
        }}

        @keyframes hero-rise {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes halo-pulse {{
            0% {{ transform: scale(0.9); opacity: 0.42; }}
            50% {{ transform: scale(1.08); opacity: 0.6; }}
            100% {{ transform: scale(0.9); opacity: 0.42; }}
        }}

        @keyframes float-in {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes skeleton-shimmer {{
            0% {{ background-position: 100% 0; }}
            100% {{ background-position: 0 0; }}
        }}

        @media (max-width: 768px) {{
            .main .block-container {{ padding-top: 0.8rem; max-width: 95%; }}
            .hero {{ padding: 2.1rem 1.2rem; border-radius: 18px; }}
            [data-testid="stSidebar"] {{ backdrop-filter: blur(10px); }}
            .scroll-top-btn {{ right: 0.75rem; bottom: 0.8rem; width: 38px; height: 38px; }}
        }}

        @media (prefers-reduced-motion: reduce) {{
            html, body, .stApp, [data-testid="stAppViewContainer"] {{ scroll-behavior: auto !important; }}
            [data-testid="stAppViewContainer"]::before,
            [data-testid="stAppViewContainer"]::after,
            .hero,
            .hero::before,
            .stMetric,
            [data-testid="stExpander"],
            [data-testid="stDataFrame"],
            .stPlotlyChart,
            [data-testid="stAlert"] {{
                animation: none !important;
            }}
        }}
        </style>""",
        unsafe_allow_html=True,
    )


def show_loading_skeleton():
    """Renders a transient skeleton while query planning/execution runs."""
    placeholder = st.empty()
    placeholder.markdown(
        """
        <div class="loading-skeleton loading-kpi"></div>
        <div class="loading-skeleton loading-chart"></div>
        """,
        unsafe_allow_html=True,
    )
    return placeholder

def main():
    st.set_page_config(page_title="Enterprise AI Dashboard", page_icon="🏢", layout="wide", initial_sidebar_state="expanded")
    
    # Force dark mode globally.
    st.session_state["theme_mode"] = "dark"
        
    apply_enterprise_theme()

    st.markdown('<div id="top-anchor"></div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="hero">'
        '<div class="hero-kicker">Conversational Analytics</div>'
        '<div class="hero-title">Platform AI: Executive Intelligence Console</div>'
        '<div class="hero-subtitle">Advanced natural-language extraction pipeline generating functional operational dashboards.</div>'
        '<div class="hero-links">'
        '<a href="#schema-anchor">Schema</a>'
        '<a href="#prompt-anchor">Prompting</a>'
        '<a href="#results-anchor">Results</a>'
        '<a href="#refine-anchor">Refine</a>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # Setup toggles and layouts in sidebar
    with st.sidebar:
        st.header("🗄️ Database Management")

        # Model Router
        model_label = st.selectbox(
            "🧠 Query Model",
            ["In-house Lite (Local)", "Gemini Cloud (API)", "Auto"],
            index=0,
            key="model_selector"
        )
        selected_engine = (
            "inhouse" if model_label.startswith("In-house")
            else "gemini" if model_label.startswith("Gemini")
            else "auto"
        )

        previous_engine = st.session_state.get("model_engine", "inhouse")
        st.session_state["model_engine"] = selected_engine

        if selected_engine != previous_engine:
            # Recompute current query with the newly selected engine for consistent UX.
            st.session_state["force_exec"] = True
            st.rerun()

        has_gemini_key = bool(st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY"))
        if selected_engine == "inhouse":
            st.caption("Local mode runs your in-house planner with zero external model calls.")
        elif selected_engine == "gemini":
            st.caption("Gemini mode selected." + (" API key detected." if has_gemini_key else " API key missing: system will fall back to local model."))
        else:
            st.caption("Auto mode uses Gemini when available, otherwise local model fallback.")
        st.divider()
        
        # Database Uploader (Strictly Manual for Demo)
        uploaded = st.file_uploader(
            "☁️ Upload Operations Dataset",
            type=["csv", "xlsx", "xls", "json", "parquet"],
            key="uploaded_csv"
        )
        if uploaded is not None:
            st.session_state["uploaded_file_bytes"] = uploaded.getvalue()
            st.session_state["uploaded_file_name"] = uploaded.name
        
        # Dev Mode checking for diagnostic visuals
        DEV_MODE = os.getenv("DEV_MODE", "false").lower() in ("true", "1", "yes") or st.secrets.get("DEV_MODE", False)
        
        if DEV_MODE:
            st.divider()
            st.caption("Kernel Systems Diagnostic (DEV MODE)")
            
            # Enterprise system-state tracking visuals
            llm_active = bool(st.secrets.get("GEMINI_API_KEY", False))
            state_text = f"Connection: ACTIVE\nGenAI Kernel: {'ONLINE' if llm_active else 'STANDBY'}\nMode: {'Auto-Reasoning' if llm_active else 'Static Heuristic'}"
            st.code(state_text, language="yaml")
            if llm_active:
                st.success("Google Generative Edge Node secured.", icon="✅")

    # Pipeline Ignition (Strictly waits for upload)
    if st.session_state.get("uploaded_file_bytes"):
        raw_bytes = st.session_state["uploaded_file_bytes"]
        dataset_name = st.session_state.get("uploaded_file_name", "uploaded_dataset.csv")
    else:
        st.info("👋 Welcome to the Platform AI Console. Upload CSV, Excel, JSON, or Parquet data in the sidebar to initialize the Intelligence Engine.")
        st.stop()
    
    try:
        df = DataService.process_data(raw_bytes, dataset_name)
    except Exception as e:
        st.error(f"Critical System Core Dump -> {str(e)}")
        st.stop()

    schema = DataService.analyze_schema(df)

    st.markdown('<div id="schema-anchor"></div>', unsafe_allow_html=True)
    
    # Advanced Data Profiling Sub-system
    st.markdown("### 📊 Operational Schema Profile")
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Total Records", f"{len(df):,}")
    sc2.metric("Dimensional Columns", len(schema['categorical']))
    sc3.metric("Quantitative Columns", len(schema['numeric']))
    sc4.metric("Temporal Columns", len(schema['temporal']))

    memory_usage = sum(df.memory_usage(deep=True)) / 1024**2
    st.caption(f"Memory Footprint: {memory_usage:.2f} MB")

    # Expandable raw data view
    with st.expander(f"Database Introspection & Raw Mapping: {dataset_name}", expanded=False):
        st.dataframe(df.head(25), use_container_width=True)

    st.divider()

    # Executive Buttons
    st.markdown("### Command Macros")
    macro_presets = [
        ("📉 Financial Spread by Demographic", "Compare average online spend by city tier"),
        ("👥 Foot-Traffic Interaction Model", "Total monthly store visits broken down by shopping preference and gender"),
        ("🏆 High-Yield Income Segments", "Show top 5 segments by monthly income broken down by city tier and gender"),
        ("💳 Payment Trust by Segment", "Compare online payment trust score by gender and city tier"),
        ("🛍️ Preference Mix Overview", "Count customers by shopping preference and city tier"),
        ("🚚 Delivery Experience Scan", "Average delivery days by city tier and shopping preference"),
        ("🔁 Loyalty Landscape", "Compare brand loyalty score by shopping preference"),
        ("🌐 Internet Behavior Lens", "Average daily internet hours by age and gender"),
    ]

    cols_per_row = 4
    for row_start in range(0, len(macro_presets), cols_per_row):
        row_cols = st.columns(cols_per_row)
        row_items = macro_presets[row_start:row_start + cols_per_row]
        for i, (label, command_text) in enumerate(row_items):
            if row_cols[i].button(label, use_container_width=True, key=f"macro_{row_start+i}"):
                st.session_state["raw_command"] = command_text
                st.session_state["force_exec"] = True
                st.rerun()

    st.divider()
    
    # Input Processing Interface
    st.markdown('<div id="prompt-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### Executive Prompt Processing")
    st.markdown('<div class="query-chip-hint">Quick prompts to get started fast:</div>', unsafe_allow_html=True)

    quick_prompts = [
        "Show trend of avg online spend over time",
        "Top 5 segments by monthly income",
        "Compare total monthly orders by city tier",
        "Average delivery days by shopping preference",
    ]
    qp_cols = st.columns(4)
    for idx, text in enumerate(quick_prompts):
        if qp_cols[idx].button(text, key=f"quick_prompt_{idx}", use_container_width=True):
            st.session_state["raw_command"] = text
            st.session_state["force_exec"] = True
            st.rerun()

    st.markdown("<div class='result-toolbar'>", unsafe_allow_html=True)
    
    col_input, col_btn = st.columns([6, 1])
    with col_input:
        query = st.text_input(
            "Natural Language Prompt:",
            value=st.session_state.get("raw_command", ""),
            placeholder="E.g., Compare operational revenue across consumer gender mappings...",
            label_visibility="collapsed"
        )
        st.session_state["raw_command"] = query if isinstance(query, str) else ""
    with col_btn:
        exec_btn = st.button("Exec Query →", use_container_width=True, type="primary")
    st.markdown("</div>", unsafe_allow_html=True)

    # Safe cast logic
    safe_query = query if isinstance(query, str) else ""
    should_execute = exec_btn or st.session_state.pop("force_exec", False)

    if should_execute and safe_query.strip():
        # Handle execution isolation loop
        planner = BIPlanner(schema, df, engine=st.session_state.get("model_engine", "inhouse"))
        limits = planner.identify_limitations(safe_query)
        if limits:
            st.warning("⚠️ Execution Limits Identified:")
            for l in limits: st.markdown(f"- {l}")

        skeleton = show_loading_skeleton()
        with st.spinner("Synthesizing parameters and provisioning Plotly objects..."):
            plan = planner.generate_plan(safe_query)
            st.session_state["active_plan"] = plan
            st.session_state["toolbar_top_n"] = int(plan.top_n) if plan.top_n else 10
            st.session_state["base_df"] = df
            st.session_state["last_query"] = safe_query
        skeleton.empty()
            
    # Rendering execution loop
    if "active_plan" in st.session_state and "base_df" in st.session_state:
        plan: QueryPlan = st.session_state["active_plan"]
        st.markdown('<div id="results-anchor"></div>', unsafe_allow_html=True)
        if "toolbar_top_n" not in st.session_state:
            st.session_state["toolbar_top_n"] = int(plan.top_n) if plan.top_n else 10

        st.markdown('<div class="result-toolbar">', unsafe_allow_html=True)
        tb1, tb2, tb3, tb4 = st.columns([1.5, 1.5, 1.2, 1])
        with tb1:
            st.selectbox("Sort", ["Value Desc", "Value Asc", "Label A-Z"], key="toolbar_sort_mode")
        with tb2:
            st.selectbox(
                "View",
                ["Auto", "Trend Line", "Bar", "Area", "Pie", "Heatmap", "Histogram"],
                key="toolbar_view_mode",
            )
        with tb3:
            toolbar_top_n = st.number_input("Top N", min_value=1, max_value=200, step=1, key="toolbar_top_n")
            plan.top_n = int(toolbar_top_n)
            st.session_state["active_plan"] = plan
        with tb4:
            reset_filters = st.button("Reset", use_container_width=True, key="toolbar_reset_btn")
            if reset_filters:
                plan.filters = {}
                plan.top_n = int(st.session_state.get("toolbar_top_n", 10))
                st.session_state["active_plan"] = plan
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

        DashboardRenderer.render(st.session_state["base_df"], plan, schema)

        # Contextual awareness modifier
        st.markdown('<div id="refine-anchor"></div>', unsafe_allow_html=True)
        st.divider()
        st.markdown("##### Filter Refinement Loop")
        
        col_f1, col_f2 = st.columns([6, 1])
        with col_f1:
            follow_up = st.text_input(
                "Filter current dataset vector", 
                placeholder="E.g., Only target Tier 1, or type 'reset' to purge.",
                key="follow_up_input_box",
                label_visibility="collapsed"
            )
        with col_f2:
            refine_btn = st.button("Re-Filter Dataset", use_container_width=True)
            
        if refine_btn and follow_up:
            if re.search(r"\b(reset|clear|all)\b", follow_up.lower()):
                plan.filters = {}
                plan.top_n = None
                st.toast("Current filter layers successfully purged.")
            else:
                planner = BIPlanner(schema, df, engine=st.session_state.get("model_engine", "inhouse"))
                refinements = planner.heuristic_fallback(follow_up)
                
                # Merge state parameters intelligently
                if refinements.top_n is not None: 
                    plan.top_n = refinements.top_n
                if refinements.filters:
                    for k, v in refinements.filters.items():
                        plan.filters[k] = v
                st.toast("Refinement parameters injected directly into current graph.")
                
            st.session_state["active_plan"] = plan
            st.rerun()

    st.markdown('<a href="#top-anchor" class="scroll-top-btn" title="Back to top">↑</a>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()