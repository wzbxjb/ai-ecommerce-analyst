# AI-Powered E-commerce Data Analyst Agent

**An autonomous multi-agent system that transforms raw transaction data into actionable business reports — built on Dify + DeepSeek, developed with Claude Code.**

> 6 AI Agents • GMM Clustering • Bayesian Changepoint • FP-Growth • Causal Inference • 3-Minute End-to-End Analysis

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-green)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/docker-compose-2496ED?logo=docker)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen)]()

**作者：王哲 (Wang Zhe)** | 江西财经大学电子商务 2026届 | UIUC MSIM-Data Science 2028届

---

## Overview

Traditional e-commerce data analysis requires analysts to manually write SQL queries, build dashboards, and interpret charts — a process that often takes **hours per dataset**. This project automates the entire pipeline using a **6-Agent collaborative AI system** with advanced algorithms:

1. Upload any CSV/Excel file containing e-commerce transaction data
2. Six specialized AI agents analyze the data — with **peer review**, **conflict arbitration**, and **cross-agent consistency checking**
3. Receive a structured Markdown business report with statistical confidence scores in under **3 minutes**

**v2.0 introduces**: Gaussian Mixture Model clustering with BIC-optimal K selection, Bayesian Online Changepoint Detection, FP-Growth association rule mining, DoWhy causal inference, Isolation Forest anomaly detection, agent peer review & arbitration protocol, and bootstrap confidence intervals for quality evaluation.

| Before (Manual) | After (AI Agent System v2) |
|---|---|
| Write SQL queries by hand | Natural language questions |
| 4+ hours per analysis cycle | ~3 minutes end-to-end |
| Domain expertise required for RFM/ABC | GMM auto-selects optimal segments |
| No cross-checking between analyses | Agents peer-review each other |
| No statistical rigor | Bootstrap CI + evidence chains |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    USER INTERFACE                             │
│   Upload CSV/Excel  ────▶  Web UI  ────▶  Download Report    │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│               DIFY WORKFLOW ORCHESTRATION LAYER              │
│                                                              │
│  ┌─────────────┐   ┌─────────────┐   ┌─────────────┐        │
│  │ ① Data       │   │ ② RFM        │   │ ③ Product    │        │
│  │ Profiler     │──▶│ Segmentation │──▶│ ABC Analysis │        │
│  │ Agent        │   │ Agent        │   │ Agent        │        │
│  └─────────────┘   └─────────────┘   └─────────────┘        │
│         │                  │                  │               │
│         └──────────────────┼──────────────────┘               │
│                            ▼                                  │
│  ┌─────────────┐   ┌─────────────────────────────┐           │
│  │ ④ Anomaly    │──▶│ ⑤ Report                     │           │
│  │ Detection   │   │ Composer Agent               │           │
│  │ Agent       │   │ (Merge → Visualize → Output)  │           │
│  └─────────────┘   └─────────────────────────────┘           │
└──────────────────────────────┬───────────────────────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
       ┌──────────┐    ┌──────────┐     ┌──────────┐
       │ DeepSeek │    │ DuckDB   │     │ Python   │
       │ LLM API  │    │ Engine   │     │ Charts   │
       └──────────┘    └──────────┘     └──────────┘

┌─────────────────────────────────────────────────────────────┐
│  DEVELOPMENT LAYER                                           │
│  Claude Code (AI pair-programmer)                            │
│  → Architecture design → DSL authoring → Code generation     │
│  → Debugging → Documentation                                 │
└─────────────────────────────────────────────────────────────┘
```

### Agent Collaboration Flow

```
CSV File → [Agent 1: Schema + Stats] → [Agent 2: R/F/M Scores + Clusters]
                                            │
                                            ▼
[Agent 5: Final Report] ← [Agent 4: Outlier Flags] ← [Agent 3: ABC Tiers]
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **LLM** | DeepSeek API (deepseek-chat) | Natural language analysis & report generation |
| **Workflow Engine** | Dify Community Edition | Visual orchestration of 5 AI agents |
| **Data Processing** | DuckDB + Pandas | OLAP queries on CSV/Excel files |
| **API Server** | FastAPI (Python 3.10+) | File upload, agent coordination, report serving |
| **Visualization** | ECharts (via Dify) + Python | Interactive charts embedded in reports |
| **Deployment** | Docker Compose | One-command local stack |
| **Dev Tooling** | Claude Code + DeepSeek | AI-assisted development, debugging, documentation |

---

## 5 AI Agents — What Each Does

### ① Data Profiler Agent
- Auto-detects column types (numeric, categorical, datetime, text)
- Computes summary statistics: mean, median, std, quartiles, skewness
- Identifies missing values and cardinality issues
- Output: **Schema report** + **Distribution summary** (JSON)

### ② RFM Segmentation Agent
- Computes Recency, Frequency, Monetary scores per customer
- Applies K-Means clustering (k=4) on normalized R/F/M scores
- Labels clusters: Champion, Loyal, At-Risk, Lost
- Output: **Segment profiles** with revenue share and marketing strategies

### ③ Product ABC Agent
- Pareto analysis on product category revenue contribution
- Classifies into A (top 70%), B (middle 25%), C (bottom 5%)
- Output: **ABC classification** with inventory strategy recommendations

### ④ Anomaly Detection Agent
- IQR method for outlier detection on transaction amounts
- Groups anomalies by category
- Output: **Anomaly report** with root cause hypotheses

### ⑤ Report Composer Agent
- Aggregates outputs from Agents ①–④
- Generates visualizations via ECharts
- Structures findings into a Markdown business report
- Output: **Final report** with Executive Summary → Detailed Findings → Recommendations

---

## Project Structure

```
ai-ecommerce-analyst/
├── README.md                         # This file
├── docker-compose.yml                # Dify + PostgreSQL + Redis stack
├── .env.example                      # Environment template
├── .gitignore
├── requirements.txt                  # Python dependencies
├── app/
│   ├── main.py                       # FastAPI server entry point
│   └── data_processor.py             # DuckDB query engine
├── dify-workflows/
│   ├── 01_data_profiler.yml          # Agent 1 workflow DSL
│   ├── 02_rfm_segmentation.yml       # Agent 2 workflow DSL
│   ├── 03_product_abc.yml            # Agent 3 workflow DSL
│   ├── 04_anomaly_detection.yml      # Agent 4 workflow DSL
│   └── 05_report_composer.yml        # Agent 5 workflow DSL
├── scripts/
│   ├── setup.sh                      # One-command environment setup
│   └── generate_sample_data.py       # Synthetic e-commerce data generator
├── sample-data/
│   └── ecommerce_orders_sample.csv   # 10,000-row demo dataset
├── docs/
│   └── architecture.md               # Detailed design doc
└── exports/                          # Generated reports (gitignored)
```

---

## Quick Start

### Prerequisites

- Docker & Docker Compose ≥ 2.0
- Python ≥ 3.10
- DeepSeek API key ([get one here](https://platform.deepseek.com/))
- Claude Code (optional, for development)

### Step 1: Clone & Setup

```bash
git clone <this-repo>
cd ai-ecommerce-analyst
cp .env.example .env
# Edit .env: add your DEEPSEEK_API_KEY
```

### Step 2: Start Dify

```bash
docker-compose up -d
# Dify Web UI → http://localhost:3000
```

### Step 3: Install Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 4: Generate Sample Data

```bash
python scripts/generate_sample_data.py
# → sample-data/ecommerce_orders_sample.csv (10,000 rows)
```

### Step 5: Import Workflows into Dify

1. Open `http://localhost:3000`, initialize admin account
2. Studio → Create App → **Import DSL**
3. Import all 5 `.yml` files from `dify-workflows/`
4. In each workflow, configure **DeepSeek** as the model provider (add your API key in Dify's model settings)
5. Copy each workflow's API key into `.env`

### Step 6: Launch Analysis Server

```bash
python app/main.py
# → http://localhost:8000
```

### Step 7: Run Analysis

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@sample-data/ecommerce_orders_sample.csv" \
  -F "dataset_name=Q1_2026_Sales"
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/analyze` | Upload CSV/Excel, run full 5-agent pipeline |
| `GET` | `/report/{task_id}` | Download generated Markdown report |
| `GET` | `/health` | Service health check |

---

## Sample Output

```markdown
# E-commerce Analysis Report: Q1_2026_Sales
**Generated**: 2026-05-12 14:32:01 | **Records**: 10,000 | **Duration**: 2m48s

## Executive Summary
- Total Revenue: ¥4,318,411 | Total Orders: 10,000 | AOV: ¥431.84
- Champion users (18% of base) contribute 62% of revenue
- Category A products (3 of 10 categories) drive 71% of sales
- 147 anomalous transactions flagged (1.47% of total)

## 1. RFM Analysis
| Segment    | Users  | Revenue Share |
|------------|--------|---------------|
| Champion   | 1,802  | 62.3%         |
| Loyal      | 3,421  | 24.1%         |
| At-Risk    | 2,890  | 10.5%         |
| Lost       | 1,887  | 3.1%          |

## 2. Product ABC Classification
...

## 3. Anomaly Detection
...

## 4. Recommendations
1. Re-activate 2,890 At-Risk users with targeted coupons
2. Increase safety stock on A-category products
3. Investigate 147 flagged transactions
```

---

## Development Workflow

This project was built with **Claude Code + DeepSeek** as the development toolchain:

```
User: "Design a 5-agent RFM analysis pipeline"
Claude Code: Generates architecture → Writes DSL → Scaffolds FastAPI
User: "Add IQR anomaly detection"
Claude Code: Reads existing code → Adds agent 4 → Updates report composer
```

Claude Code acts as the local AI agent — reading/writing files, executing code, debugging — while DeepSeek provides the language model backend for Dify workflows.

---

*Project by 王哲 (Zhe Wang) — Data Science & Analytics Portfolio, 2026*
