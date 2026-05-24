"""FastAPI server — multi-agent e-commerce data analysis.

Endpoints:
  POST /analyze       — Upload file, run Dify + algorithm pipeline, return report
  POST /analyze/v2    — Upload file, run full multi-agent orchestration (NEW)
  GET  /report/{task_id}    — Download generated report
  GET  /quality/{task_id}   — Get agent quality evaluation (NEW)
  GET  /health        — Service health check
"""

import os
import time
import uuid
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from data_processor import DataProcessor
from orchestrator import AgentOrchestrator
from evaluation import QualityEvaluator, ConsistencyChecker

load_dotenv()

app = FastAPI(
    title="AI E-commerce Analyst Agent",
    description="5-Agent collaborative AI system for automated e-commerce data analysis",
    version="1.0.0",
)

# --- Config ---
DIFY_BASE = os.getenv("DIFY_API_URL", "http://localhost:5001/v1")
EXPORT_DIR = Path(os.getenv("EXPORT_DIR", "exports"))
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Dify workflow API keys (set in .env)
WORKFLOW_KEYS = {
    "data_profiler": os.getenv("DIFY_KEY_PROFILER", ""),
    "rfm_segmentation": os.getenv("DIFY_KEY_RFM", ""),
    "product_abc": os.getenv("DIFY_KEY_ABC", ""),
    "anomaly_detection": os.getenv("DIFY_KEY_ANOMALY", ""),
    "report_composer": os.getenv("DIFY_KEY_REPORT", ""),
}

# In-memory task store (production: use Redis)
tasks: dict[str, dict] = {}


# --- Helpers ---

async def _call_dify_workflow(workflow_name: str, inputs: dict) -> dict:
    """Call a Dify workflow via REST API, return the outputs dict."""
    api_key = WORKFLOW_KEYS.get(workflow_name)
    if not api_key:
        return {"error": f"No API key configured for {workflow_name}"}

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{DIFY_BASE}/workflows/run",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "inputs": inputs,
                "response_mode": "blocking",
                "user": "ai-analyst-system",
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("data", {}).get("outputs", {})


# --- Endpoints ---

@app.get("/health")
async def health_check():
    """Check if Dify service is reachable."""
    status = {"app": "ok", "timestamp": time.time()}

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{DIFY_BASE}/workspaces", headers={
                "Authorization": f"Bearer {list(WORKFLOW_KEYS.values())[0]}"
            })
            status["dify"] = "ok" if resp.status_code in (200, 401, 403) else "error"
    except Exception:
        status["dify"] = "unreachable"

    return JSONResponse(status)


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), dataset_name: str = Form("dataset")):
    """Upload CSV/Excel, run the 5-agent pipeline, return report path."""
    if not file.filename:
        raise HTTPException(400, "No file provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".csv", ".xlsx", ".xls"):
        raise HTTPException(400, f"Unsupported format: {suffix}")

    task_id = uuid.uuid4().hex[:12]
    file_path = UPLOAD_DIR / f"{task_id}{suffix}"
    content = await file.read()
    file_path.write_bytes(content)

    tasks[task_id] = {"status": "processing", "started_at": time.time()}

    try:
        processor = DataProcessor()
        df = processor.load_file(str(file_path))

        # --- Agent 1: Data Profiler ---
        tasks[task_id]["stage"] = "1/5 Data Profiling"
        schema = processor.get_schema_profile(df)
        numeric_stats = processor.get_numeric_stats(df)
        profiler_input = {
            "dataset_name": dataset_name,
            "schema": processor.to_json(schema),
            "numeric_stats": processor.to_json(numeric_stats),
        }
        profiler_output = await _call_dify_workflow("data_profiler", profiler_input)

        # --- Agent 2: RFM Segmentation ---
        tasks[task_id]["stage"] = "2/5 RFM Segmentation"
        customer_col = _guess_column(df, ["customer_id", "user_id", "buyer_id", "客户ID"])
        date_col = _guess_column(df, ["order_date", "date", "transaction_date", "日期", "订单日期"])
        amount_col = _guess_column(df, ["amount", "total", "revenue", "sales", "金额", "销售额"])
        rfm_df = processor.compute_rfm(df, customer_col, date_col, amount_col)
        rfm_input = {
            "rfm_data": processor.to_json(rfm_df.to_dict(orient="records")),
            "customer_col": customer_col,
        }
        rfm_output = await _call_dify_workflow("rfm_segmentation", rfm_input)

        # --- Agent 3: Product ABC ---
        tasks[task_id]["stage"] = "3/5 Product ABC Classification"
        category_col = _guess_column(df, ["category", "product_category", "品类", "类别"])
        abc_df = processor.compute_abc(df, category_col, amount_col)
        abc_input = {
            "abc_data": processor.to_json(abc_df.to_dict(orient="records")),
            "category_col": category_col,
            "value_col": amount_col,
        }
        abc_output = await _call_dify_workflow("product_abc", abc_input)

        # --- Agent 4: Anomaly Detection ---
        tasks[task_id]["stage"] = "4/5 Anomaly Detection"
        anomalies = processor.detect_anomalies(df, amount_col)
        anomaly_input = {
            "anomaly_data": processor.to_json(anomalies.to_dict(orient="records")),
            "total_rows": len(df),
            "column_analyzed": amount_col,
        }
        anomaly_output = await _call_dify_workflow("anomaly_detection", anomaly_input)

        # --- Agent 5: Report Composer ---
        tasks[task_id]["stage"] = "5/5 Report Generation"
        report_input = {
            "dataset_name": dataset_name,
            "profiler_summary": processor.to_json(profiler_output),
            "rfm_summary": processor.to_json(rfm_output),
            "abc_summary": processor.to_json(abc_output),
            "anomaly_summary": processor.to_json(anomaly_output),
        }
        report_output = await _call_dify_workflow("report_composer", report_input)

        report_content = report_output.get("report_markdown", str(report_output))
        report_path = EXPORT_DIR / f"{task_id}_{dataset_name}_report.md"
        report_path.write_text(report_content, encoding="utf-8")

        duration = round(time.time() - tasks[task_id]["started_at"], 1)
        tasks[task_id].update({
            "status": "completed",
            "duration_seconds": duration,
            "report_path": str(report_path),
            "report_size_bytes": report_path.stat().st_size,
        })

        return JSONResponse({
            "task_id": task_id,
            "status": "completed",
            "duration_seconds": duration,
            "report_url": f"/report/{task_id}",
            "summary": report_output.get("executive_summary", ""),
        })

    except Exception as e:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["error"] = str(e)
        raise HTTPException(500, f"Pipeline failed: {e}") from e

    finally:
        if file_path.exists():
            file_path.unlink()


@app.get("/report/{task_id}")
async def get_report(task_id: str):
    """Download a generated report by task ID."""
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    if task["status"] != "completed":
        raise HTTPException(409, f"Task not ready (status: {task['status']})")

    report_path = Path(task["report_path"])
    if not report_path.exists():
        raise HTTPException(404, "Report file missing")

    return FileResponse(
        report_path,
        media_type="text/markdown",
        filename=f"{task_id}_report.md",
    )


@app.post("/analyze/v2")
async def analyze_v2(
    file: UploadFile = File(...),
    dataset_name: str = Form("dataset"),
    peer_review: bool = Form(True),
    causal_analysis: bool = Form(True),
):
    """Run the full multi-agent orchestrated analysis pipeline (v2).

    Uses the new AgentOrchestrator with GMM clustering, Isolation Forest,
    Bayesian changepoint detection, FP-Growth association mining, and
    DoWhy causal inference — plus peer review and conflict arbitration.
    """
    if not file.filename:
        raise HTTPException(400, "No file provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".csv", ".xlsx", ".xls"):
        raise HTTPException(400, f"Unsupported format: {suffix}")

    task_id = uuid.uuid4().hex[:12]
    file_path = UPLOAD_DIR / f"{task_id}_v2{suffix}"
    content = await file.read()
    file_path.write_bytes(content)

    tasks[task_id] = {"status": "processing", "started_at": time.time(), "version": "v2"}

    try:
        tasks[task_id]["stage"] = "Loading data"
        processor = DataProcessor()
        df = processor.load_file(str(file_path))

        # Run the orchestrated pipeline
        tasks[task_id]["stage"] = "Running multi-agent orchestration"
        orchestrator = AgentOrchestrator(
            enable_peer_review=bool(peer_review),
            enable_causal=bool(causal_analysis),
        )
        result = orchestrator.run(
            df,
            dataset_name=dataset_name,
        )

        # Build report
        tasks[task_id]["stage"] = "Building report"
        report_data = result.to_summary_dict()
        report_md = _build_markdown_report(result)

        report_path = EXPORT_DIR / f"{task_id}_{dataset_name}_v2_report.md"
        report_path.write_text(report_md, encoding="utf-8")

        # Evaluate agent quality
        tasks[task_id]["stage"] = "Evaluating agent quality"
        evaluator = QualityEvaluator()
        checker = ConsistencyChecker()

        all_msg_dicts = [m.to_dict() for m in result.messages]
        agent_scores = {}
        for agent_name in set(m["sender"] for m in all_msg_dicts):
            agent_scores[agent_name] = evaluator.evaluate_agent(
                agent_name, all_msg_dicts
            )

        consistency = checker.check(all_msg_dicts)

        duration = round(time.time() - tasks[task_id]["started_at"], 1)
        tasks[task_id].update({
            "status": "completed",
            "duration_seconds": duration,
            "report_path": str(report_path),
            "orchestration_result": report_data,
            "quality_scores": {
                name: {
                    "mean_composite": s.mean_composite,
                    "ci_lower": s.ci_lower,
                    "ci_upper": s.ci_upper,
                    "n_findings": s.n_findings,
                }
                for name, s in agent_scores.items()
            },
            "consistency": {
                "agreement_score": consistency.agreement_score,
                "n_contradictions": consistency.n_contradictions,
                "is_consistent": consistency.is_consistent(),
            },
        })

        return JSONResponse({
            "task_id": task_id,
            "status": "completed",
            "version": "v2",
            "duration_seconds": duration,
            "report_url": f"/report/{task_id}",
            "quality_url": f"/quality/{task_id}",
            "summary": {
                "n_agents": result.n_agents,
                "n_findings": result.n_messages,
                "calibrated_confidence": result.calibrated_confidence,
                "n_contradictions": len(result.contradictions),
                "consistency_score": consistency.agreement_score,
            },
        })

    except Exception as e:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["error"] = str(e)
        raise HTTPException(500, f"Pipeline v2 failed: {e}") from e

    finally:
        if file_path.exists():
            file_path.unlink()


@app.get("/quality/{task_id}")
async def get_quality_report(task_id: str):
    """Get agent quality evaluation for a completed v2 analysis."""
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    if task.get("version") != "v2":
        raise HTTPException(400, "Quality reports only available for v2 analyses")
    if task["status"] != "completed":
        raise HTTPException(409, f"Task not ready (status: {task['status']})")

    return JSONResponse({
        "task_id": task_id,
        "quality_scores": task.get("quality_scores", {}),
        "consistency": task.get("consistency", {}),
    })


def _build_markdown_report(result) -> str:
    """Build a structured Markdown report from orchestration results."""
    r = result
    report = r.report
    if report is None:
        return "# Analysis Report\n\nNo report generated."

    payload = report.payload
    lines = [
        f"# AI E-commerce Analysis Report",
        f"",
        f"**Dataset:** {r.dataset_name} | **Task ID:** {r.task_id}",
        f"**Agents Engaged:** {r.n_agents} | **Duration:** {r.duration_seconds:.1f}s",
        f"**Overall Confidence:** {r.calibrated_confidence}",
        f"",
        f"---",
        f"",
        f"## Executive Summary",
        f"",
        payload.get("executive_summary", "Analysis complete."),
        f"",
        f"## Confidence Distribution",
        f"",
    ]

    conf = payload.get("confidence_distribution", {})
    for level, count in conf.items():
        lines.append(f"- **{level}**: {count} findings")

    lines.extend(["", "## Key Findings", ""])
    for kf in payload.get("key_findings", [])[:10]:
        lines.append(f"- **[{kf['agent']}]** ({kf['confidence']}): {kf['finding'][:150]}")

    if payload.get("contradictions"):
        lines.extend(["", "## Contradictions & Warnings", ""])
        for c in payload["contradictions"]:
            lines.append(f"- {c.get('challenged_by', 'unknown')}: {c.get('reason', '')[:200]}")

    lines.extend(["", "## All Agent Messages", ""])
    for msg in payload.get("all_messages", []):
        sender = msg.get("sender", "?")
        mtype = msg.get("type", "?")
        content = msg.get("content", "")[:120]
        lines.append(f"- **[{sender}]** ({mtype}): {content}")

    return "\n".join(lines)


@app.get("/tasks")
async def list_tasks():
    """List recent analysis tasks."""
    return JSONResponse({
        tid: {"status": t["status"], "duration_seconds": t.get("duration_seconds")}
        for tid, t in tasks.items()
    })


def _guess_column(df, candidates: list[str]) -> str:
    """Find the first candidate column that exists in the DataFrame."""
    for col in candidates:
        if col in df.columns:
            return col
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(str_cols) > 0:
        return str_cols[0]
    return df.columns[0]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
