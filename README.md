# Conversational AI for Instant BI Dashboards

## What This Solves
Non-technical users can ask questions in natural language and get immediate dashboard views without writing SQL or configuring BI tools.

## Features
- Natural language query input for dashboard generation
- Automatic metric, aggregation, and chart selection
- Interactive Plotly charts (bar, pie, grouped bar, heatmap, histogram)
- Temporal-aware charting (automatic line/area charts when date or time columns are detected)
- Follow-up conversation to refine filters ("chat with the dashboard")
- Hallucination/limitation handling for unsupported fields
- SQL-backed execution path via in-memory SQLite for generated aggregations
- Data-format agnostic flow via CSV, Excel, JSON, and Parquet upload
- Optional Gemini integration for smarter planning
- Optional FastAPI backend endpoint for API-style usage

## Tech Stack
- Frontend + App Runtime: Streamlit
- API Backend (optional): FastAPI
- Data Processing: Pandas
- Query Execution: SQLite (in-memory)
- Visualization: Plotly
- LLM (optional): Google Gemini API (google-generativeai)

## Project Structure
- app.py: main app, NLP planning pipeline, SQL execution, chart rendering, follow-up filters
- api.py: optional FastAPI endpoint for programmatic analysis
- requirements.txt: dependencies
- Customer Behaviour (Online vs Offline).csv: provided dataset
- PRESENTATION_SCRIPT.md: ready 10-minute talk track and live demo flow
- GITHUB_PUBLISH.md: step-by-step guide to publish and get public repo link

## Setup
1. Create a virtual environment (recommended).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Configure Gemini:
   - Set environment variable `GEMINI_API_KEY`
   - Optional model override: `GEMINI_MODEL` (default: `gemini-1.5-flash`)
   - Never commit real secrets to git; use `.env` locally or `.streamlit/secrets.toml`
4. Run app:
   ```bash
   streamlit run app.py
   ```
5. (Optional) Run backend API:
   ```bash
   uvicorn api:app --reload --port 8000
   ```

## How It Works (Architecture)
1. User enters a plain-English business prompt.
2. Planner layer:
   - Uses Gemini (if key is configured), otherwise heuristic planner.
   - Extracts metric, aggregation, dimensions, top-N, filters.
3. Guardrails:
   - Validates columns against actual schema.
   - Warns when requested concepts do not exist in data.
4. Query engine:
   - Applies filters in Pandas and executes aggregation through in-memory SQLite.
5. Visualization engine:
   - Chooses chart types based on dimensions and temporal detection, then renders Plotly visuals.
6. Follow-up layer:
   - Parses additional prompts to modify filters and top-N in-place.

## Problem Statement Coverage
- Working prototype web app: Yes (Streamlit interface, interactive generated dashboard).
- Natural language to charts/insights: Yes (Gemini planner + heuristic fallback).
- Cohesive real-time dashboard: Yes (single-flow generation with KPIs + insights + chart set).
- Follow-up questions bonus: Yes (filter and top-N updates from follow-up prompt).
- Data format agnostic bonus: Yes (CSV upload support plus robust parsing fallback).

## Known Limitation (Dataset-Specific)
- The bundled dataset has no true date/quarter/region/product columns.
- When those concepts are requested, the app warns instead of fabricating values.
- If an uploaded dataset includes temporal columns, the app switches to trend-friendly line charts.

## Suggested Demo Queries (Progressively Complex)
1. Basic:
   - "Show average online spend by gender."
2. Comparative:
   - "Compare total monthly online orders by city tier and shopping preference."
3. Advanced + Follow-up:
   - "Show top 5 segments by average store spend, broken down by gender and city tier."
   - Follow-up: "Now only Female in Tier 1"

## 10-Minute Presentation Outline
1. Problem (1 min): business users blocked by BI complexity.
2. Live architecture slide (2 min): Prompt -> Planner -> Guardrails -> Pandas -> Plotly.
3. Live demo query 1 (2 min): quick single-dimension result.
4. Live demo query 2 (2 min): multi-dimension grouped view + heatmap.
5. Live demo query 3 + follow-up (2 min): top-N + dashboard chat refinement.
6. Wrap-up (1 min): limitations, roadmap (SQL connector, RAG, multi-dataset joins).

For a complete speaker-ready script, use PRESENTATION_SCRIPT.md.

## Notes on This Dataset
The provided CSV appears to be wrapped in a webarchive-like format. The app includes a robust fallback parser that extracts and reconstructs tabular data from embedded content.
