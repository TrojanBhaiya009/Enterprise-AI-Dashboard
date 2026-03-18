from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app import BIPlanner, DataService, QueryExecutor

app = FastAPI(title="Conversational BI API", version="1.0.0")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    query: str = Form(...),
    engine: str = Form("inhouse"),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        df = DataService.process_data(raw_bytes, file.filename or "uploaded_dataset.csv")
        schema = DataService.analyze_schema(df)

        planner = BIPlanner(schema=schema, df=df, engine=engine)
        plan = planner.generate_plan(query)

        agg_df, working_df, generated_sql = QueryExecutor.execute(plan, df, schema)

        return {
            "query": query,
            "engine": engine,
            "schema": schema,
            "plan": {
                "title": plan.title,
                "metric": plan.metric,
                "agg": plan.agg,
                "dimensions": plan.dimensions,
                "top_n": plan.top_n,
                "filters": plan.filters,
                "explanation": plan.explanation,
            },
            "sql": generated_sql,
            "rows_after_filters": int(len(working_df)),
            "result": agg_df.to_dict(orient="records"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
