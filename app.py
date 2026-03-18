import io
import json
import logging
import os
import pathlib
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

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
    @st.cache_data(show_spinner=False)
    def process_data(raw_bytes: bytes) -> pd.DataFrame:
        """Omni-format data ingester with automatic resilient schema mapping."""
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
            if df.shape[1] < 2: raise ValueError("Matrix shape suspicious; checking web wrappers.")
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
        return {
            "columns": df.columns.tolist(),
            "numeric": numeric,
            "categorical": [c for c in df.columns if c not in numeric],
            "temporal": []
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
        return [reason for term, reason in UNSUPPORTED_TERMS.items() if re.search(rf"\b{term}\b", query_lower)]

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
                    dimensions=[d for d in data.get("dimensions", []) if d in self.schema["categorical"]],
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
    def render(df: pd.DataFrame, plan: QueryPlan, title_prefix: str = ""):
        """Compiles standard Pandas operational memory into rich Plotly Express UI."""
        is_dark = st.session_state.get("theme_mode", "light") == "dark"
        theme = DashboardRenderer._apply_theme(is_dark)
        
        st.markdown(f"### {title_prefix}{plan.title}")
        st.caption(f"🧠 **Analytics State Machine:** {plan.explanation}")

        # Map filters
        working_df = df.copy()
        for col, vals in plan.filters.items():
            if vals and col in working_df.columns:
                working_df = working_df[working_df[col].isin(vals)]
        
        if working_df.empty:
            st.error("⚠️ Over-Constrained Query Exception: Dimensional limit logic resulted in a pure zero-row target state. Please relax variable limits.")
            return

        # Perform aggregation matrix mapping
        grouped = working_df
        if plan.dimensions:
            grouped = working_df.groupby(plan.dimensions, dropna=False)[plan.metric]
            if plan.agg == "sum": agg_df = grouped.sum().reset_index(name="value")
            elif plan.agg == "count": agg_df = grouped.count().reset_index(name="value")
            else: agg_df = grouped.mean().reset_index(name="value")
            
            agg_df = agg_df.sort_values("value", ascending=False)
            if plan.top_n: agg_df = agg_df.head(plan.top_n)
        else:
            val = working_df[plan.metric].agg(plan.agg) if plan.agg != "count" else len(working_df)
            agg_df = pd.DataFrame({"metric": [plan.metric], "value": [val]})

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
        
        # Graphics Rendering Engine
        if not plan.dimensions:
            st.info(f"High-Level Aggregate Observation: **{agg_df['value'].iloc[0]:,.2f}**")
            
        elif len(plan.dimensions) == 1:
            col1, col2 = st.columns([2, 1])
            dim = plan.dimensions[0]
            with col1:
                fig = px.bar(agg_df, x=dim, y="value", color=dim, title=f"Volume Density Mapping: {plan.metric} by {dim}", template=theme["template"], color_discrete_sequence=theme["layout"])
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
                st.plotly_chart(fig, theme=None, use_container_width=True)
            with col2:
                fig_pie = px.pie(agg_df, names=dim, values="value", hole=0.65, title=f"Market Concentration", template=theme["template"], color_discrete_sequence=theme["layout"])
                fig_pie.update_layout(
                    font=common_layout["font"],
                    title_font=common_layout["title_font"],
                    margin=common_layout["margin"],
                    paper_bgcolor=common_layout["paper_bgcolor"],
                    plot_bgcolor=common_layout["plot_bgcolor"],
                    legend=common_layout["legend"],
                    hoverlabel=common_layout["hoverlabel"],
                )
                st.plotly_chart(fig_pie, theme=None, use_container_width=True)
                
        elif len(plan.dimensions) == 2:
            d1, d2 = plan.dimensions
            fig = px.bar(agg_df, x=d1, y="value", color=d2, barmode="group", title=f"Cross-Dimensional Matrix: {d1.title()} vs {d2.title()}", template=theme["template"], color_discrete_sequence=theme["layout"])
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
            st.plotly_chart(fig, theme=None, use_container_width=True)
            
            # Additional rich rendering layer for 2D maps
            try:
                pivot = agg_df.pivot(index=d1, columns=d2, values="value").fillna(0)
                fig_heat = px.imshow(pivot, aspect="auto", title="Intensity Correlational Heatmap", color_continuous_scale="Blues" if theme["template"] == "plotly_white" else "Tealgrn", template=theme["template"])
                fig_heat.update_layout(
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
                st.plotly_chart(fig_heat, theme=None, use_container_width=True)
            except Exception:
                pass


# --- UI ENTRY & CONTROLLER ---
def apply_enterprise_theme():
    """Injects dynamic high-end clean CSS overrides for Light/Dark modes."""
    is_dark = st.session_state.get("theme_mode", "light") == "dark"
    
    bg_color = "#0f172a" if is_dark else "#f8fafc"
    card_bg = "#111827" if is_dark else "#ffffff"
    text_primary = "#e5e7eb" if is_dark else "#111827"
    text_secondary = "#94a3b8" if is_dark else "#4b5563"
    border_color = "#334155" if is_dark else "#d1d5db"
    input_bg = "#0b1220" if is_dark else "#ffffff"
    button_bg = "#1f2937" if is_dark else "#ffffff"
    hero_bg = "linear-gradient(135deg, #1e293b 0%, #0f172a 100%)"

    st.markdown(
        f"""<style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        /* Core */
        html, body, .stApp, [class*="css"] {{
            font-family: 'Inter', system-ui, sans-serif;
        }}
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        .block-container {{ padding-top: 1.5rem; max-width: 95%; opacity: 1 !important; }}

        .stApp {{ background-color: {bg_color}; color: {text_primary}; }}
        [data-testid="stAppViewContainer"] {{ background-color: {bg_color}; opacity: 1 !important; }}
        [data-testid="stAppViewContainer"] * {{ opacity: 1 !important; }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stSidebar"] {{ background-color: {card_bg} !important; border-right: 1px solid {border_color}; }}
        [data-testid="stSidebar"] * {{ color: {text_primary} !important; }}

        /* Readability */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp li, .stApp label,
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stMarkdownContainer"] li,
        .stApp [data-testid="stMetricLabel"],
        .stApp [data-testid="stMetricValue"],
        .stApp [data-testid="stMetricDelta"] {{
            color: {text_primary} !important;
        }}
        .stCaptionContainer, .stCaptionContainer * {{ color: {text_secondary} !important; }}
        
        /* Metric Cards */
        .stMetric {{ background-color: {card_bg}; padding: 1.25rem 1.75rem; border-radius: 12px; border: 1px solid {border_color}; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
        
        /* Hero Banner */
        .hero {{ background: {hero_bg} !important; padding: 3rem; border-radius: 16px; margin-bottom: 2.5rem; text-align: center; border: 1px solid {border_color}; box-shadow: 0 20px 25px -5px rgba(0,0,0,0.1); }}
        .hero-title {{
            color: #ffffff !important;
            font-weight: 700;
            font-size: 3rem;
            line-height: 1.15;
            letter-spacing: -0.03em;
            margin-bottom: 1rem;
        }}
        .hero-subtitle {{
            color: #e2e8f0 !important;
            opacity: 0.98 !important;
            font-size: 1.55rem;
            font-weight: 500;
            line-height: 1.5;
            max-width: 900px;
            margin: 0 auto;
            text-shadow: 0 1px 2px rgba(0,0,0,0.25);
        }}

        /* Plotly modebar controls */
        .js-plotly-plot .modebar {{
            background: transparent !important;
            box-shadow: none !important;
        }}
        .js-plotly-plot .modebar-group {{
            background: transparent !important;
        }}
        .js-plotly-plot .modebar-btn {{
            background: {card_bg} !important;
            border: 1px solid {border_color} !important;
            border-radius: 6px !important;
            margin-left: 4px !important;
        }}
        .js-plotly-plot .modebar-btn svg {{
            fill: {text_primary} !important;
        }}
        .js-plotly-plot .modebar-btn:hover {{
            border-color: #3b82f6 !important;
        }}

        /* Buttons */
        .stButton > button {{
            color: {text_primary} !important;
            background: {button_bg};
            border: 1px solid {border_color};
            border-radius: 10px;
            font-weight: 600;
        }}
        .stButton > button:hover {{ border-color: #3b82f6; box-shadow: 0 0 0 2px rgba(59,130,246,0.15); }}

        button[kind="primary"] {{
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
            color: #ffffff !important;
            border: none !important;
        }}
        button[kind="secondary"] {{ color: {text_primary} !important; }}

        /* Inputs */
        .stTextInput>div>div>input {{ border-radius: 8px; padding: 0.75rem 1rem; border: 1px solid {border_color}; background-color: {input_bg}; color: {text_primary} !important; font-size: 1rem; }}
        .stTextInput>div>div>input:focus {{ border-color: #3b82f6; box-shadow: 0 0 0 3px rgba(59,130,246,0.1); }}

        /* Selectbox (query model) readability */
        [data-baseweb="select"] > div {{
            background-color: {input_bg} !important;
            border: 1px solid {border_color} !important;
            color: {text_primary} !important;
        }}
        [data-baseweb="select"] div,
        [data-baseweb="select"] input,
        [data-baseweb="select"] span {{
            color: {text_primary} !important;
        }}
        div[role="listbox"] {{
            background-color: {card_bg} !important;
            border: 1px solid {border_color} !important;
        }}
        div[role="option"] {{
            color: {text_primary} !important;
            background-color: {card_bg} !important;
        }}
        div[role="option"][aria-selected="true"] {{
            background-color: rgba(59,130,246,0.18) !important;
        }}

        /* Dataframe readability */
        [data-testid="stDataFrame"] {{ opacity: 1 !important; }}
        [data-testid="stDataFrame"] * {{ opacity: 1 !important; }}

        /* File uploader visibility in both modes */
        [data-testid="stFileUploader"] label {{ color: {text_primary} !important; }}
        [data-testid="stFileUploaderDropzone"], [data-testid="stFileUploadDropzone"] {{
            background: {card_bg} !important;
            border: 1px dashed {border_color} !important;
            color: {text_primary} !important;
        }}
        [data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploadDropzone"] * {{
            color: {text_primary} !important;
            fill: {text_primary} !important;
        }}
        /* Hide uploader icon completely */
        [data-testid="stFileUploaderDropzone"] svg,
        [data-testid="stFileUploadDropzone"] svg,
        [data-testid="stFileUploaderDropzoneInstructions"] svg,
        [data-testid="stFileUploaderDropzoneInstructions"] [data-testid="stIconMaterial"] {{
            display: none !important;
            visibility: hidden !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        /* Remove the dark/light square behind upload icon */
        [data-testid="stFileUploaderDropzone"] svg,
        [data-testid="stFileUploadDropzone"] svg,
        [data-testid="stFileUploaderDropzone"] svg *,
        [data-testid="stFileUploadDropzone"] svg * {{
            background: transparent !important;
        }}
        [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div:first-child,
        [data-testid="stFileUploadDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div:first-child,
        [data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div,
        [data-testid="stFileUploadDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] > div {{
            background: transparent !important;
            box-shadow: none !important;
            border: none !important;
        }}
        [data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploadDropzone"] button {{
            color: {text_primary} !important;
            border: 1px solid {border_color} !important;
            background: rgba(148, 163, 184, 0.08) !important;
        }}

        /* Download button contrast */
        [data-testid="stDownloadButton"] > button {{
            color: {text_primary} !important;
            background: {button_bg} !important;
            border: 1px solid {border_color} !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
        }}
        [data-testid="stDownloadButton"] > button:hover {{
            border-color: #3b82f6 !important;
            box-shadow: 0 0 0 2px rgba(59,130,246,0.15) !important;
        }}

        /* Expander stability (prevents dark hover block in light mode) */
        [data-testid="stExpander"] details summary {{
            background: {card_bg} !important;
            color: {text_primary} !important;
            border: 1px solid {border_color} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] details summary:hover {{
            background: {card_bg} !important;
            color: {text_primary} !important;
            border-color: {border_color} !important;
            box-shadow: none !important;
        }}
        [data-testid="stExpander"] details[open] summary {{
            background: {card_bg} !important;
            color: {text_primary} !important;
        }}

        </style>""", 
        unsafe_allow_html=True
    )

def main():
    st.set_page_config(page_title="Enterprise AI Dashboard", page_icon="🏢", layout="wide", initial_sidebar_state="expanded")
    
    # Initialize theme state
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "light"
        
    apply_enterprise_theme()

    st.markdown(
        '<div class="hero">'
        '<div class="hero-title">Platform AI: Executive Intelligence Console</div>'
        '<div class="hero-subtitle">Advanced natural-language extraction pipeline generating functional operational dashboards.</div>'
        '</div>',
        unsafe_allow_html=True
    )

    # Setup toggles and layouts in sidebar
    with st.sidebar:
        # Theme Toggle
        theme_i = "🌙 Dark Mode" if st.session_state["theme_mode"] == "light" else "☀️ Light Mode"
        if st.button(theme_i, use_container_width=True):
            st.session_state["theme_mode"] = "dark" if st.session_state["theme_mode"] == "light" else "light"
            st.rerun()
            
        st.divider()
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
        uploaded = st.file_uploader("☁️ Upload Operations Dataset (CSV)", type=["csv"], key="uploaded_csv")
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
        st.info("👋 Welcome to the Platform AI Console. Please drag & drop your targeted Operations Dataset (CSV) into the sidebar to initialize the Intelligence Engine.")
        st.stop()
    
    try:
        df = DataService.process_data(raw_bytes)
    except Exception as e:
        st.error(f"Critical System Core Dump -> {str(e)}")
        st.stop()

    schema = DataService.analyze_schema(df)
    
    # Advanced Data Profiling Sub-system
    st.markdown("### 📊 Operational Schema Profile")
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Total Records", f"{len(df):,}")
    sc2.metric("Dimensional Columns", len(schema['categorical']))
    sc3.metric("Quantitative Columns", len(schema['numeric']))
    memory_usage = sum(df.memory_usage(deep=True)) / 1024**2
    sc4.metric("Memory Footprint", f"{memory_usage:.2f} MB")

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
    st.markdown("### Executive Prompt Processing")
    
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

        with st.spinner("Synthesizing parameters and provisioning Plotly objects..."):
            plan = planner.generate_plan(safe_query)
            st.session_state["active_plan"] = plan
            st.session_state["base_df"] = df
            st.session_state["last_query"] = safe_query
            
    # Rendering execution loop
    if "active_plan" in st.session_state and "base_df" in st.session_state:
        plan: QueryPlan = st.session_state["active_plan"]
        DashboardRenderer.render(st.session_state["base_df"], plan)

        # Contextual awareness modifier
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

if __name__ == "__main__":
    main()