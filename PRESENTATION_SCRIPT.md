# 10-Minute Presentation Script

## Slide 1: Problem (1 min)
- Business users need insights fast, but SQL/BI tooling creates dependency on data teams.
- Result: reporting bottlenecks and delayed decisions.

Talk track:
This tool lets executives ask plain-English business questions and instantly get an interactive dashboard.

## Slide 2: Solution Overview (1.5 min)
- Conversational dashboard generator for non-technical users.
- Input: natural-language business prompt.
- Output: charts, KPIs, and auto insights.

Talk track:
The app converts language into a plan, validates against real schema, then builds visual analytics in seconds.

## Slide 3: Architecture (2 min)
- Prompt -> Planner (Gemini or heuristic fallback)
- Guardrails -> schema validation + unsupported request detection
- Data engine -> Pandas filtering and aggregations
- Visualization -> Plotly interactive charts
- Follow-up -> chat-style refinements on existing dashboard

Talk track:
The system is robust even without API key because heuristic planning ensures graceful fallback.

## Slide 4: Live Demo Query 1 (1.5 min)
Prompt:
Show average online spend by gender.

What to highlight:
- Correct dimension detection (gender)
- Correct chart selection (bar + share)
- Auto insights panel

## Slide 5: Live Demo Query 2 (1.5 min)
Prompt:
Compare total monthly online orders by city tier and shopping preference.

What to highlight:
- Multi-dimensional grouping
- Grouped bar + heatmap
- Tooltips and interactivity

## Slide 6: Live Demo Query 3 + Follow-up (2 min)
Prompt:
Show top 5 segments by average store spend, broken down by gender and city tier.

Follow-up:
Now only Female in Tier 1.

What to highlight:
- Top-N support
- Follow-up filtering (chat with dashboard)
- Real-time dashboard regeneration

## Slide 7: Hallucination Handling + Limits (0.5 min)
Prompt:
Show monthly sales for Q3 by region and product category.

Expected response:
- App warns that quarter, region, and product fields do not exist in this dataset.
- It does not fabricate values.

## Slide 8: Impact + Roadmap (0.5 min)
- Immediate value: self-service BI for non-technical leaders.
- Next steps: SQL connector, role-based access, multi-table joins, downloadable reports.

## Demo Checklist
- Launch app and ensure data loaded.
- Keep these four prompts ready in copy buffer.
- Use one-click demo buttons for speed.
- Keep one browser tab with README open for architecture reference.
