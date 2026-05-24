# Architecture Document — AI E-commerce Analyst Agent

## Design Philosophy

This system follows a **multi-agent orchestration pattern** where specialized AI agents collaborate through structured data exchange. Instead of a monolithic LLM application, each agent focuses on one analytical domain and passes structured results to the next via JSON.

## Development Toolchain

The project was built using **Claude Code + DeepSeek** as the development toolchain:

```
Developer ←→ Claude Code (local AI agent)
                 │
                 ├── Reads/writes project files
                 ├── Generates Dify workflow DSL
                 ├── Scaffolds FastAPI server
                 ├── Debugs pipeline issues
                 └── Generates documentation
                        │
                        ▼
                 DeepSeek API (LLM backend)
```

Claude Code is the local AI agent that handles the full development lifecycle — architecture design, DSL authoring, code generation, debugging, and documentation. DeepSeek provides the LLM backend for both Claude Code and the Dify workflows.

## System Components

### 1. Data Layer (DuckDB)
- In-memory OLAP database for fast analytical queries
- Handles CSV, Excel, and SQLite ingestion
- Schema inference, statistical profiling, data transformation
- Zero-configuration — no separate database server needed

### 2. LLM Layer (DeepSeek API)
- DeepSeek-chat model for natural language analysis
- Called through Dify's built-in model provider
- ~¥1 per million tokens — cost-effective for production use
- Configurable via environment variables

### 3. Workflow Orchestration Layer (Dify)
- Visual drag-and-drop workflow builder
- 5 independent workflows (agents), each with:
  - Start node: Input variable definitions
  - Code nodes: Data parsing, transformation, clustering (Python)
  - LLM nodes: Natural language analysis and insight generation
  - End node: Structured output variables
- Agents communicate via JSON payloads passed through the FastAPI orchestration layer

### 4. API Layer (FastAPI)
- RESTful interface for file upload and pipeline execution
- Coordinates sequential agent execution
- Handles error recovery and task status tracking
- Serves generated reports for download

## Agent Communication Protocol

Each agent receives JSON input and produces JSON output:

```
Input JSON → [Code Node: Validate] → [LLM Node: Analyze] → [Code Node: Format] → Output JSON
```

The FastAPI server coordinates sequential execution:

```python
Agent1_output → Agent2_input
Agent2_output → Agent3_input
...
Agent4_output ─┐
Agent3_output ─┤→ Agent5_input
Agent2_output ─┤
Agent1_output ─┘
```

## Extending the System

To add a new analysis agent:
1. Create a new Dify workflow with appropriate input/output variables
2. Add a `_call_dify_workflow()` invocation in `app/main.py`
3. Wire its output to the Report Composer Agent's input
4. Export the workflow DSL to `dify-workflows/`
