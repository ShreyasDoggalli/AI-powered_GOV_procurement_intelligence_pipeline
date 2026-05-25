<div align="center">

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-Autoencoder-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/TensorFlow-DNN%20Risk%20Scorer-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
<img src="https://img.shields.io/badge/PostgreSQL-Star%20Schema-336791?style=for-the-badge&logo=postgresql&logoColor=white"/>
<img src="https://img.shields.io/badge/Apache%20Airflow-Orchestration-017CEE?style=for-the-badge&logo=apacheairflow&logoColor=white"/>
<img src="https://img.shields.io/badge/OpenAI-LLM%20Analysis-412991?style=for-the-badge&logo=openai&logoColor=white"/>
<img src="https://img.shields.io/badge/Docker-Containerised-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
<img src="https://img.shields.io/badge/Plotly%20Dash-Dashboard-3F4F75?style=for-the-badge&logo=plotly&logoColor=white"/>

<br/><br/>

# 🏛️ AI-Powered Government Procurement Intelligence Pipeline

### *Detecting corruption, anomalies, and procurement risk at scale using Deep Learning and Generative AI*

<br/>

> **Masters-level Portfolio Project** — Data Engineering · MLOps · LLM/GenAI · Government Open Data

<br/>

</div>

---

## 📌 Overview

Governments worldwide spend **trillions of dollars** through public procurement every year — yet a significant portion is lost to corruption, bid-rigging, single-supplier dominance, and opaque award practices. This project builds an **end-to-end, production-grade intelligence pipeline** that:

- 🔄 **Ingests** open government procurement datasets from 4 real-world APIs & registries
- 🧹 **Transforms** raw data into a clean, analytics-ready **PostgreSQL star schema**
- 🤖 **Detects anomalies** using both deterministic rule-based logic and a **PyTorch Autoencoder**
- 📊 **Scores risk** per contract with a **TensorFlow/Keras Deep Neural Network** (LOW → CRITICAL)
- 🧠 **Analyses contracts** using **LLM-powered chain-of-thought reasoning** (OpenAI / mock mode)
- 💡 **Generates executive insights** via few-shot prompt engineering and GenAI
- 📈 **Visualises everything** in an interactive **Plotly Dash dashboard**
- ⏱️ **Orchestrates** the full workflow with **Apache Airflow** DAGs (weekly + monthly schedules)

---

## 🏗️ System Architecture

```
╔══════════════════════════════════════════════════════════════════════════╗
║                    ORCHESTRATION  —  Apache Airflow                      ║
║   ┌─────────────────────┐          ┌─────────────────────┐               ║
║   │  procurement_pipeline│          │    enrichment_dag    │               ║
║   │  @weekly             │          │    @monthly          │               ║
║   └──────────┬───────────┘          └──────────┬──────────┘               ║
╚═════════════╪════════════════════════════════╪═════════════════════════════╝
              │                                │
╔═════════════▼════════════════════════════════▼═════════════════════════════╗
║                        DATA INGESTION LAYER                                ║
║  ┌────────────────┐  ┌──────────────┐  ┌──────────────┐  ┌─────────────┐  ║
║  │  World Bank    │  │   OCDS API   │  │ Transparency │  │  World Bank │  ║
║  │  Procurement   │  │  (Releases)  │  │  Int'l CPI   │  │  GDP Data   │  ║
║  │  ~5,000+ rows  │  │  ~500+ rows  │  │  ~180 rows   │  │ ~2,700 rows │  ║
║  └────────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬──────┘  ║
╚══════════╪═══════════════╪═══════════════╪══════════════╪═══════════════════╝
           └───────────────┴───────────────┴──────────────┘
                                    │  data/raw/
╔═══════════════════════════════════▼═════════════════════════════════════════╗
║                      TRANSFORMATION LAYER                                   ║
║  ┌────────────┐  ┌──────────────────┐  ┌─────────────┐  ┌───────────────┐  ║
║  │  Cleaning  │  │  Normalisation   │  │    Star     │  │    Rule-Based │  ║
║  │  Staging   │  │  Vendors / FX    │  │   Schema    │  │    Anomaly    │  ║
║  └────────────┘  └──────────────────┘  └─────────────┘  │    Flags      │  ║
║                                                          └───────────────┘  ║
╚══════════════════════════════════════╪══════════════════════════════════════╝
                                       │  data/processed/
╔══════════════════════════════════════▼══════════════════════════════════════╗
║                    AI / ML INTELLIGENCE LAYER                               ║
║  ┌─────────────────┐  ┌──────────────────┐  ┌─────────────────────────────┐║
║  │  PyTorch        │  │  TensorFlow      │  │  LLM / GenAI                │║
║  │  Autoencoder    │  │  DNN Risk Scorer │  │  Contract Analysis           │║
║  │  Anomaly Detect │  │  0–1 Risk Score  │  │  Chain-of-Thought Prompts   │║
║  └─────────────────┘  └──────────────────┘  └─────────────────────────────┘║
║  ┌──────────────────────────────────────────────────────────────────────┐   ║
║  │  AI-Assisted Code Analysis  (Python AST + LLM suggestions)          │   ║
║  └──────────────────────────────────────────────────────────────────────┘   ║
╚══════════════════════════════════════╪══════════════════════════════════════╝
                                       │
╔══════════════════════════════════════▼══════════════════════════════════════╗
║              DATA WAREHOUSE  —  PostgreSQL (Star Schema)                    ║
║         fact_contracts ←→ dim_vendors │ dim_buyers │ dim_countries          ║
║                              dim_sectors │ dim_date                         ║
╚══════════════════════════════════════╪══════════════════════════════════════╝
                                       │
╔══════════════════════════════════════▼══════════════════════════════════════╗
║                      PRESENTATION LAYER                                     ║
║  ┌──────────────────────────┐   ┌──────────────────────────────────────┐   ║
║  │  Plotly Dash Dashboard   │   │  Jupyter Notebooks                   │   ║
║  │  KPIs │ Maps │ Tables    │   │  EDA · Anomaly · Vendor · Geo        │   ║
║  └──────────────────────────┘   └──────────────────────────────────────┘   ║
╚═════════════════════════════════════════════════════════════════════════════╝
```

---

## ⚡ Quick Start

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10+ | Required |
| PostgreSQL | 14+ | Optional — pipeline outputs CSVs without DB |
| Docker & Compose | Latest | Optional — for containerised setup |
| pip | Latest | Package manager |

### 1 · Clone & Install

```bash
git clone https://github.com/shreyasdoggalli/AI-powered_GOV_procurement_intelligence_pipeline.git
cd AI-powered_GOV_procurement_intelligence_pipeline

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2 · Configure Environment

```bash
cp .env .env.local   # then edit with your credentials
```

| Variable | Description | Default |
|---|---|---|
| `DB_HOST` | PostgreSQL host | `localhost` |
| `DB_PORT` | PostgreSQL port | `5432` |
| `DB_USER` | Database user | `postgres` |
| `DB_PASSWORD` | Database password | *(required)* |
| `DB_NAME` | Database name | `procurement_intelligence` |
| `OPENAI_API_KEY` | OpenAI key for LLM features | *(optional — mock mode if absent)* |

### 3 · Run the Pipeline

```bash
# ─── Full pipeline (ingest → transform → anomaly → AI → load) ───
python main.py

# ─── Individual steps ────────────────────────────────────────────
python main.py --step ingest        # Fetch data from 4 sources
python main.py --step transform     # Clean + build star schema
python main.py --step anomaly       # Run rule-based anomaly flags
python main.py --step ai-train      # Train PyTorch + TensorFlow models
python main.py --step ai-predict    # AI inference + LLM analysis
python main.py --step ai-analyze    # LLM contract analysis & GenAI insights
python main.py --step code-quality  # AI-assisted code quality scan
python main.py --step load          # Load to PostgreSQL
python main.py --step dashboard     # Launch Dash at http://localhost:8050
```

### 4 · Docker (Optional)

```bash
docker-compose up --build
# Dashboard → http://localhost:8050
# Airflow   → http://localhost:8080
```

### 5 · Explore

```bash
jupyter notebook notebooks/
python main.py --step dashboard
```

---

## 📦 Data Sources

| Source | Type | Volume | Key Fields |
|---|---|---|---|
| **World Bank Procurement** | REST API | ~5,000+ contracts | `contract_amount`, `supplier`, `procurement_method` |
| **OCDS Releases** | JSON API | ~500+ awards | `award_amount`, `num_tenderers`, `buyer`, `supplier` |
| **Transparency Int'l CPI** | CSV | ~180 countries | `country`, `cpi_score` |
| **World Bank GDP** | REST API | ~2,700 data points | `country`, `year`, `gdp_usd` |

---

## 🗄️ Star Schema

```
                      ┌──────────────────┐
                      │   dim_vendors    │
                      │  vendor_id (PK)  │
                      │  vendor_name     │
                      │  country_code    │
                      └────────┬─────────┘
                               │
┌──────────────────┐   ┌───────▼──────────┐   ┌──────────────────┐
│   dim_buyers     │   │  fact_contracts  │   │  dim_countries   │
│  buyer_id (PK)   ├──►│  contract_id(PK) │◄──│  country_id (PK) │
│  buyer_name      │   │  vendor_id (FK)  │   │  country_name    │
│  country_code    │   │  buyer_id (FK)   │   │  cpi_score       │
└──────────────────┘   │  country_id (FK) │   │  gdp_usd         │
                       │  sector_id (FK)  │   └──────────────────┘
┌──────────────────┐   │  date_id (FK)    │   ┌──────────────────┐
│   dim_sectors    │   │  amount_usd      │   │    dim_date      │
│  sector_id (PK)  ├──►│  num_tenderers   │◄──│  date_id (PK)    │
│  sector_name     │   │  anomaly_flags   │   │  year, quarter   │
└──────────────────┘   │  risk_score      │   │  month, day      │
                       └──────────────────┘   └──────────────────┘
```

---

## 🔍 Anomaly Detection Engine

The pipeline uses a **two-tier detection strategy** — deterministic rules for interpretability, deep learning for pattern generalisation.

### Tier 1 — Rule-Based Flags

| Flag | Logic | Risk Signal |
|---|---|---|
| `is_single_bid` | `num_tenderers == 1` | Potential bid-rigging |
| `is_fast_award` | Award-to-publish gap < 7 days | Pre-arranged contract |
| `is_price_outlier` | `\|Z-score\| > 2.5` within sector | Price manipulation |
| `is_vendor_concentrated` | HHI index per buyer > 0.25 | Monopolistic supply |
| `is_contract_splitting` | Same vendor+buyer, < 30 days, below threshold | Evading oversight |
| `is_repeat_vendor` | Vendor appears 3+ times with same buyer | Preferential awarding |

### Tier 2 — PyTorch Autoencoder

A deep autoencoder learns the **latent distribution of normal contracts**. Rows with high reconstruction error are flagged — catching anomalies that no explicit rule would catch.

```
Input (n features) → Encoder [256 → 128 → 64] → Latent Space
                  → Decoder [64 → 128 → 256]  → Reconstruction
Anomaly Score = MSE(input, reconstruction)
```

---

## 🤖 AI & ML Features

| Feature | Technology | Detail |
|---|---|---|
| **Deep Anomaly Detection** | PyTorch Autoencoder | Learns normal contract fingerprints; flags high-reconstruction-error outliers |
| **Risk Scoring** | TensorFlow / Keras DNN | Predicts 0–1 continuous risk score → classified LOW / MEDIUM / HIGH / CRITICAL |
| **Contract Analysis** | OpenAI API (+ mock mode) | Chain-of-thought reasoning over contract metadata; produces structured risk narratives |
| **Executive Insight Generation** | GenAI / Few-shot Prompting | Pattern detection across entire portfolio; generates board-ready summaries |
| **Prompt Engineering** | Structured Templates | CoT, few-shot, structured-output, and variable-interpolation patterns in `ai/prompts.py` |
| **Code Quality Analysis** | Python AST + LLM | Static complexity, docstring coverage, type-hint analysis + AI-powered refactoring suggestions |

---

## 📊 Dashboard

The **Plotly Dash** dashboard provides:

- **KPI Cards** — Total spend, contracts flagged, average risk score, single-bid rate
- **Choropleth Map** — Risk distribution by country
- **Time-Series** — Contract volumes and anomaly trends over time
- **Vendor Network Graph** — Buyer–vendor relationship clusters (NetworkX)
- **Anomaly Table** — Drilldown with all flag columns and AI risk labels
- **CPI Correlation** — Scatter plot: CPI score vs single-bid rate per country

```bash
python main.py --step dashboard
# → http://localhost:8050
```

---

## 🌊 Airflow Orchestration

| DAG | Schedule | Description |
|---|---|---|
| `procurement_pipeline_dag` | `@weekly` | Full ETL: ingest → clean → star schema → load → anomaly flags |
| `enrichment_dag` | `@monthly` | Refresh CPI + GDP → update `dim_countries` |

Features: retry logic (2 retries), XCom logging, task-level state tracking.

---

## 🧪 Testing

```bash
# Run all tests (50+ test cases)
pytest tests/ -v

# Run AI-specific tests
pytest tests/test_ai.py -v

# Coverage report
pytest tests/ --cov=. --cov-report=html
```

---

## 📁 Project Structure

```
AI-powered_GOV_procurement_intelligence_pipeline/
│
├── 📂 ai/                              # AI / ML intelligence module
│   ├── pytorch_anomaly_detector.py    #  PyTorch autoencoder (anomaly detection)
│   ├── tensorflow_risk_scorer.py      #  TensorFlow DNN (risk scoring 0–1)
│   ├── llm_contract_analyzer.py       #  LLM-powered contract analysis
│   ├── prompts.py                      #  Prompt engineering templates (CoT, few-shot)
│   ├── code_analyzer.py               #  AST + AI code quality analysis
│   ├── train_models.py                #  Unified model training pipeline
│   └── predict.py                     #  Unified AI inference pipeline
│
├── 📂 ingestion/                       # Data ingestion layer
│   ├── fetch_worldbank.py             #  World Bank procurement API
│   ├── fetch_ocds.py                  #  OCDS JSON release API
│   ├── fetch_cpi.py                   #  Transparency Int'l CPI CSV
│   ├── fetch_gdp.py                   #  World Bank GDP API
│   └── utils.py                        #  Shared utilities & logging
│
├── 📂 transformation/                  # Transformation layer
│   ├── clean_worldbank.py
│   ├── clean_ocds.py
│   ├── build_star_schema.py           #  Star schema construction
│   └── anomaly_flags.py               #  Rule-based anomaly flags
│
├── 📂 database/                        # Data warehouse layer
│   ├── schema.sql                      #  PostgreSQL DDL
│   ├── db_connect.py
│   └── load_data.py
│
├── 📂 airflow/dags/                    # Airflow orchestration
│   ├── procurement_pipeline_dag.py
│   └── enrichment_dag.py
│
├── 📂 dashboard/                       # Plotly Dash visualisation
│   └── app.py
│
├── 📂 notebooks/                       # Jupyter EDA notebooks
│   ├── 01_eda_overview.ipynb
│   ├── 02_anomaly_analysis.ipynb
│   ├── 03_vendor_concentration.ipynb
│   └── 04_geo_analysis.ipynb
│
├── 📂 scripts/                         # Shell automation scripts
│   ├── train_models.sh                #  GPU-aware model training
│   ├── run_pipeline.sh                #  Full pipeline runner
│   └── code_quality_check.sh          #  AI code quality scan
│
├── 📂 tests/                           # Pytest test suite (50+ tests)
│   └── test_ai.py
│
├── 📂 data/
│   ├── raw/                            #  Raw API responses (gitignored)
│   └── processed/                      #  Cleaned CSVs + mart tables (gitignored)
│
├── main.py                             # CLI entry point (10 pipeline steps)
├── requirements.txt                    # Python dependencies
├── Dockerfile                          # Container image
├── docker-compose.yml                  # Multi-container orchestration
├── .env                                # Environment variables (template)
├── .gitignore
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Deep Learning** | PyTorch (Autoencoder), TensorFlow / Keras (DNN) |
| **Data Processing** | Pandas, NumPy, scikit-learn |
| **LLM / GenAI** | OpenAI API · Chain-of-Thought · Few-Shot Prompting |
| **AI Dev Tooling** | Python AST · LLM-assisted code analysis |
| **Data Ingestion** | requests, pandas |
| **Data Warehouse** | PostgreSQL · SQLAlchemy · psycopg2 |
| **Orchestration** | Apache Airflow (weekly + monthly DAGs) |
| **Visualisation** | Plotly Dash · Seaborn · Folium · NetworkX |
| **Notebooks** | Jupyter |
| **Testing** | pytest · pytest-cov (50+ tests) |
| **Containers** | Docker · Docker Compose |
| **Shell Scripting** | Bash |
| **Version Control** | Git |

---

## 📊 Key Metrics *(populated after first pipeline run)*

| Metric | Value |
|---|---|
| Single-bid rate | *TBD* |
| Price outlier contracts flagged | *TBD* |
| Vendor concentration pairs (HHI > 0.25) | *TBD* |
| AI anomaly detection accuracy | *TBD* |
| CPI–single-bid correlation | *TBD* |

---

## 🗺️ Roadmap

- [ ] Real-time streaming ingestion via Apache Kafka
- [ ] Multi-country OCDS federation support
- [ ] Fine-tuned LLM (LoRA) for procurement-domain reasoning
- [ ] REST API layer (FastAPI) for external consumers
- [ ] Automated PDF report generation per country / sector
- [ ] CI/CD pipeline (GitHub Actions)

---

## 📝 License

This project is intended for **educational and portfolio purposes**.  
Data is sourced from publicly available government APIs and open datasets.

---

<div align="center">

**Built with 🧠 Deep Learning · 🤖 Generative AI · 📊 Data Engineering**

*Turning public procurement data into actionable intelligence*

</div>
