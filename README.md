# 🏡️ Government Procurement Intelligence Pipeline

A production-grade ETL + AI/ML pipeline that ingests open government procurement data from multiple sources, transforms it into an analyzable star schema, detects anomalies using **rule-based and deep-learning methods** (PyTorch autoencoder + TensorFlow DNN), generates insights via **LLM-powered analysis** with prompt engineering, and serves results through an interactive Plotly Dash dashboard.

> **Portfolio Project** — Masters-level Data Analyst / Data Engineer

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ORCHESTRATION (Airflow)                     │
│  ┌─────────────┐  ┌─────────────┐  ┌───────────┐  ┌─────────────┐ │
│  │ Weekly DAG   │  │ Monthly DAG │  │ Retries=2 │  │ XCom Logs   │ │
│  └──────┬──────┘  └──────┬──────┘  └───────────┘  └─────────────┘ │
└────────┬────────────────┬──────────────────────────────────────────┘
         │                │
┌────────▼────────────────▼──────────────────────────────────────────┐
│                      DATA INGESTION LAYER                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐             │
│  │World Bank│ │  OCDS    │ │   CPI    │ │   GDP    │             │
│  │Procure.  │ │ Releases │ │  Scores  │ │ Data     │             │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘             │
│       └─────────────┴────────────┴────────────┘                    │
│                         ↓ data/raw/                               │
└───────────────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼─────────────────────────────────────────┐
│                    TRANSFORMATION LAYER                            │
│  ┌──────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────────────┐ │
│  │ Cleaning │ │ Normalising  │ │  Star    │ │ Anomaly Detection│ │
│  │ & Staging│ │ Vendors/FX   │ │ Schema   │ │ (Z-score, HHI…) │ │
│  └──────────┘ └──────────────┘ └──────────┘ └──────────────────┘ │
│                         ↓ data/processed/                         │
└───────────────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼─────────────────────────────────────────┐
│                      DATA WAREHOUSE                               │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │ PostgreSQL (Star Schema)                                   │   │
│  │  fact_contracts ←→ dim_vendors, dim_buyers, dim_countries, │   │
│  │                    dim_sectors, dim_date                    │   │
│  └────────────────────────────────────────────────────────────┘   │
└───────────────────────────────────────────────────────────────────┘
                          │
┌─────────────────────────▼─────────────────────────────────────────┐
│                    PRESENTATION LAYER                              │
│  ┌────────────────┐  ┌────────────────────────────────────────┐   │
│  │ Plotly Dash    │  │ Jupyter Notebooks                      │   │
│  │ Dashboard      │  │ • EDA Overview  • Anomaly Detection    │   │
│  │ (KPIs, Maps,   │  │ • Vendor Conc.  • Geo Analysis         │   │
│  │  Tables)       │  │                                        │   │
│  └────────────────┘  └────────────────────────────────────────┘   │
└───────────────────────────────────────────────────────────────────┘
```

### AI / ML Layer

```
┌───────────────────────────────────────────────────────────────────┐
│                        AI / ML LAYER                            │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────────────┐ │
│  │ PyTorch       │  │ TensorFlow    │  │ LLM / GenAI           │ │
│  │ Autoencoder   │  │ Risk Scorer   │  │ Contract Analysis     │ │
│  │ (Anomaly Det.)│  │ (DNN w/ Keras)│  │ Prompt Engineering    │ │
│  └───────────────┘  └───────────────┘  └───────────────────────┘ │
│  ┌───────────────────────────────────────────────────────┐ │
│  │ AI-Assisted Code Analysis (AST + LLM suggestions) │ │
│  └───────────────────────────────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- PostgreSQL (optional — pipeline outputs CSVs even without a database)
- pip

### 1. Clone & Install

```bash
git clone https://github.com/your-username/procurement-intelligence.git
cd procurement-intelligence

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env .env.local  # Edit with your PostgreSQL credentials
```

Required variables in `.env`:
| Variable | Description | Default |
|---|---|---|
| `DB_HOST` | PostgreSQL host | `localhost` |
| `DB_PORT` | PostgreSQL port | `5432` |
| `DB_USER` | Database user | `postgres` |
| `DB_PASSWORD` | Database password | — |
| `DB_NAME` | Database name | `procurement_intelligence` |

### 3. Run the Pipeline

```bash
# Full pipeline (ingest → transform → anomaly → AI → load)
python main.py

# Or run individual steps
python main.py --step ingest        # Fetch data from 4 sources
python main.py --step transform      # Clean + star schema
python main.py --step anomaly        # Rule-based anomaly flags
python main.py --step ai-train       # Train PyTorch + TensorFlow models
python main.py --step ai-predict     # Run AI inference + LLM analysis
python main.py --step ai-analyze     # LLM contract analysis & GenAI insights
python main.py --step code-quality   # AI-assisted code analysis
python main.py --step load           # Load to PostgreSQL
python main.py --step dashboard      # Launch Dash app at http://localhost:8050
```

### 4. Run AI & ML Features

```bash
# Train models (PyTorch autoencoder + TensorFlow DNN)
python main.py --step ai-train

# Run inference (anomaly detection + risk scoring + LLM reports)
python main.py --step ai-predict

# Generate LLM-powered insights
python main.py --step ai-analyze

# Run AI-assisted code quality analysis
python main.py --step code-quality

# Or use Linux shell scripts
bash scripts/train_models.sh --epochs 50
bash scripts/run_pipeline.sh
bash scripts/code_quality_check.sh
```

### 5. Explore the Data

```bash
jupyter notebook notebooks/
python main.py --step dashboard
```

---

## 📦 Data Sources

| Source | Type | Records | Key Fields |
|---|---|---|---|
| **World Bank Procurement** | REST API | ~5,000+ | contract_amount, supplier, procurement_method |
| **OCDS Releases** | JSON API | ~500+ | award_amount, num_tenderers, buyer, supplier |
| **Transparency Int'l CPI** | CSV | ~180 | country, cpi_score |
| **World Bank GDP** | REST API | ~2,700 | country, year, gdp_usd |

---

## 🗄️ Star Schema

```
                    ┌──────────────┐
                    │  dim_vendors │
                    └──────┬───────┘
                           │
┌──────────────┐    ┌──────▼───────┐    ┌──────────────┐
│  dim_buyers  ├────┤    fact_     ├────┤ dim_countries │
└──────────────┘    │  contracts   │    └──────────────┘
                    ├──────────────┤
┌──────────────┐    │              │    ┌──────────────┐
│ dim_sectors  ├────┤              ├────┤   dim_date   │
└──────────────┘    └──────────────┘    └──────────────┘
```

---

## 🔍 Anomaly Detection

| Flag | Logic |
|---|---|
| **Single Bid** | `num_tenderers == 1` |
| **Fast Award** | `award_to_publish_gap_days < 7` |
| **Price Outlier** | `|Z-score| > 2.5` within sector |
| **Vendor Concentration** | HHI index per buyer > 0.25 |
| **Contract Splitting** | Same vendor+buyer, <30 days apart, below threshold |
| **Repeat Vendor** | Vendor appears 3+ times with same buyer |

---

## 🤖 AI / ML Features

| Feature | Technology | Description |
|---|---|---|
| **Anomaly Detection** | PyTorch | Autoencoder that learns normal contract patterns; flags high reconstruction-error rows |
| **Risk Scoring** | TensorFlow / Keras | DNN that predicts 0–1 risk score per contract (LOW / MEDIUM / HIGH / CRITICAL) |
| **Contract Analysis** | LLMs (OpenAI / mock) | Natural-language risk reports with chain-of-thought reasoning |
| **Insight Generation** | GenAI | Executive-level pattern detection with few-shot prompting |
| **Prompt Engineering** | Structured templates | CoT, few-shot, structured output, and variable interpolation patterns |
| **Code Analysis** | Python AST + LLM | Static analysis (complexity, docstrings, type hints) + AI-powered suggestions |

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run only AI tests
pytest tests/test_ai.py -v
```

---

## 🌊 Airflow DAGs

| DAG | Schedule | Description |
|---|---|---|
| `procurement_pipeline_dag` | `@weekly` | Full ETL: ingest → clean → schema → load → anomaly flags |
| `enrichment_dag` | `@monthly` | Refresh CPI + GDP → update dim_countries |

---

## 📁 Project Structure

```
procurement-intelligence/
├── ai/                    # AI / ML module
│   ├── pytorch_anomaly_detector.py   # PyTorch autoencoder
│   ├── tensorflow_risk_scorer.py     # TensorFlow DNN risk model
│   ├── llm_contract_analyzer.py      # LLM-powered analysis
│   ├── prompts.py                    # Prompt engineering templates
│   ├── code_analyzer.py              # AST + AI code analysis
│   ├── train_models.py               # Unified training pipeline
│   └── predict.py                    # Unified inference pipeline
├── scripts/               # Linux shell scripts
│   ├── train_models.sh      # Model training with GPU detection
│   ├── run_pipeline.sh      # Full pipeline execution
│   └── code_quality_check.sh # AI code quality analysis
├── data/raw/              # Raw API responses (gitignored)
├── data/processed/        # Staging + mart CSVs (gitignored)
├── models/                # Trained model artifacts (gitignored)
├── ingestion/             # Data fetchers (4 sources + utils)
├── transformation/        # Cleaning, normalization, star schema, anomaly flags
├── database/              # PostgreSQL DDL + data loader
├── airflow/dags/          # Airflow DAG definitions
├── dashboard/             # Plotly Dash application
├── notebooks/             # Jupyter EDA notebooks (4)
├── tests/                 # pytest unit tests (incl. AI tests)
├── main.py                # CLI entry point (10 steps)
├── requirements.txt       # Python dependencies
├── Dockerfile             # Container image
├── docker-compose.yml     # Multi-container orchestration
└── README.md              # This file
```

---

## 📊 Key Findings

> _This section will be populated after the initial pipeline run with real data._

- **Single-bid rate**: _TBD%_ of contracts awarded with only one tenderer
- **Price outliers**: _TBD_ contracts flagged as statistical outliers
- **Vendor concentration**: _TBD_ buyer-vendor pairs showing high HHI
- **CPI correlation**: _TBD_ relationship between corruption perception and single-bid rates

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Deep Learning** | PyTorch (autoencoder), TensorFlow / Keras (DNN) |
| **Data Processing** | Pandas, NumPy, scikit-learn |
| **LLM / GenAI** | OpenAI API (or mock mode), Prompt Engineering |
| **AI Dev Tools** | AST-based code analysis, AI-assisted coding |
| **Ingestion** | requests, pandas |
| **Warehouse** | PostgreSQL, SQLAlchemy, psycopg2 |
| **Orchestration** | Apache Airflow |
| **Visualization** | Plotly Dash, Seaborn, Folium, NetworkX |
| **Notebooks** | Jupyter |
| **Testing** | pytest (50+ tests) |
| **Containers** | Docker, Docker Compose |
| **Version Control** | Git, .gitignore |
| **Shell Scripting** | Bash (Linux) |

---

## 📝 License

This project is for educational and portfolio purposes.
