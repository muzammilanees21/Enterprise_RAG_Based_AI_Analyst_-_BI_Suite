# ⚡ Enterprise RAG Based Text-to-SQL Analyst & BI Suite

> **Intelligent Business Analytics. Verified AI Insights. Data-Driven Decisions.**

An enterprise-grade, read-only **RAG & Text-to-SQL AI Data Analyst & Business Intelligence Platform** that connects to **any company database** (PostgreSQL, MySQL, SQLite, CSV/Excel uploads up to 2 GB locally), enforces **AST-level read-only SQL guardrails**, and delivers interactive **BI Dashboards**, **Root Cause Analysis**, **1-Click Forecasting**, **Automated Reports**, **Slack/Email Alerts**, **Data Quality & EDA Studio**, **SQL Architect**, **Semantic Business Glossary**, and **Persistent Audit Logging**.

![Python](https://img.shields.io/badge/Python-3.11+-63B8FF?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF5B55?style=for-the-badge&logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-GenAI-A78BFA?style=for-the-badge&logo=google&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-Read--Only-35C99A?style=for-the-badge)
![Benchmark](https://img.shields.io/badge/SQL%20Benchmark-40%2F40%20(100%25)-35C99A?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-101827?style=for-the-badge)

---

## 📌 Table of Contents

- [Key Highlights & Resume Bullet](#-key-highlights--resume-bullet)
- [Screenshots](#-screenshots)
- [System Architecture](#-system-architecture)
- [Complete Feature Breakdown (13 Modules)](#-complete-feature-breakdown)
- [Security, Guardrails & Zero-Hallucination Design](#-security-guardrails--zero-hallucination-design)
- [Brand Design System & Light/Dark Mode](#-brand-design-system--theming)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start (Local Setup)](#-quick-start-local-setup)
- [Optional Login & Role Gate](#-optional-login--role-gate)
- [Streamlit Community Cloud Deployment](#-streamlit-community-cloud-deployment)
- [Scheduled Automated Reports (GitHub Actions)](#-scheduled-automated-reports-github-actions)
- [Benchmark Evaluation](#-benchmark-evaluation)
- [License](#-license)

---

## 💼 Key Highlights & Resume Bullet

> **"Architected an enterprise RAG-based Text-to-SQL & BI platform achieving 100% execution accuracy (40/40 queries) with AST-level read-only SQL guardrails, multi-database introspection (PostgreSQL/MySQL/SQLite/CSV/Excel), dataset-aware executive dashboards, statistical Root Cause Analysis, 1-Click forecasting, automated corporate reports, and persistent audit logging."**

- **Multi-Database Universal Connector:** Works with **any** company dataset — e-commerce, healthcare, HR, finance, SaaS, logistics, or custom CSV/Excel spreadsheets.
- **Zero Fake Metrics:** Dashboards, slicers, and Business Intelligence KPIs adapt strictly to actual detected columns and hide unavailable metrics gracefully.
- **Bilingual Analyst Experience:** Supports natural-language queries in both **English** and **Urdu / Roman Urdu**.
- **Currency-Aware Formatting:** Auto-detects or lets users toggle **USD (`$`)** and **PKR (`PKR Rs`)** across Chat, Dashboards, and Reports.
- **Production-Ready Security:** Backend-only API keys via `.env` / `st.secrets`, optional PBKDF2-SHA256 login gate with role labels, and strict read-only `SELECT` SQL enforcement.

---

## 📸 Screenshots

> _To display your screenshots on GitHub, save PNG captures into `docs/screenshots/` using the filenames below:_

### 1. Analyst Chat & Recommended Inquiry Cards
![Analyst Chat](docs/screenshots/01_analyst_chat.png)
_Ask plain-English or Urdu questions, view AST-verified SQL beside every answer, interactive Plotly charts, executive KPI badges, and clickable follow-ups._

### 2. Executive BI & 3D Bento Dashboards
![Executive Dashboards](docs/screenshots/02_dashboards.png)
_8 dynamic Executive Overview KPIs, interactive slicers, dataset-aware Business Intelligence, Data Visualization Center, and 3D React-style Bento suite with HTML/PDF & CSV export._

### 3. SQL Architect (Standalone Complex SQL Studio)
![SQL Architect](docs/screenshots/03_sql_architect.png)
_Generate, explain, or optimize complex CTEs, window functions, and multi-join queries across dialects without requiring an active database connection._

### 4. Root Cause Analysis & 1-Click Forecasting
![Root Cause Analysis](docs/screenshots/04_rca_forecasting.png)
_Exact variance attribution across up to 6 dimensions plus statistical time-series forecasting (Holt-Winters / Ridge + Fourier) with 95% confidence bands and anomaly detection._

### 5. Business Reports & Pearl White Preview
![Business Reports](docs/screenshots/05_business_reports.png)
_Publication-grade reports rendered on a Pearl White executive document surface with supporting charts, HTML/PDF & Markdown export, and scheduled delivery._

### 6. Data Health Profiler & Automated EDA Studio
![Data Health & EDA](docs/screenshots/06_data_health_eda.png)
_Dataset Health Scorecard (0–100), missing value/duplicate/outlier diagnostics, and 1-click cleaning synced directly back to the active database replica._

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    U["User (Browser / Streamlit UI)"] --> Auth["Optional Auth Gate (auth_manager.py)"]
    Auth --> Nav["SaaS Sidebar Navigation (app.py)"]

    Nav --> Chat["Analyst Chat (agent.py)"]
    Nav --> SQLA["SQL Architect (sql_architect.py)"]
    Nav --> Dash["Executive BI & Bento Dashboards"]
    Nav --> RCA["Root Cause Analysis (analytics_engine.py)"]
    Nav --> FC["1-Click Forecasting (analytics_engine.py)"]
    Nav --> Rep["Business Reports (report_generator.py)"]
    Nav --> Alerts["Slack & Email Alerts (alerts_manager.py)"]
    Nav --> EDA["Data Health & EDA (data_cleaner_eda.py)"]
    Nav --> Gov["Business Glossary & Audit Log (workspace_store.py)"]

    Chat --> Guard["AST SQL Guardrails (sqlglot)"]
    SQLA --> Guard
    Gov -->|"Semantic Layer Context"| Chat
    Chat -->|"Log Query Events"| Audit["SQLite Audit & Bookmarks (data/app_audit.db)"]
    SQLA -->|"Log Query Events"| Audit

    Guard --> DBM["Universal Read-Only DB Manager (db_manager.py)"]
    Dash --> DBM
    RCA --> DBM
    FC --> DBM
    Rep --> DBM
    EDA --> DBM

    DBM --> SQLite["SQLite / Default E-Commerce DB"]
    DBM --> CSV["Uploaded CSV / Excel (Chunked Ingest)"]
    DBM --> PG["PostgreSQL (Read-Only Session)"]
    DBM --> MySQL["MySQL (Read-Only Session)"]

    Chat --> LLM["Google Gemini API (Backend Env / st.secrets)"]
    SQLA --> LLM
    Rep --> LLM
```

---

## 🧩 Complete Feature Breakdown

### Core AI & BI

| Module | File | What It Does |
|---|---|---|
| **💬 Analyst Chat** | [agent.py](agent.py) | Plain-English / Urdu Text-to-SQL assistant with schema grounding, ambiguity clarification buttons, auto self-correction (up to 2 retries), executive summaries, KPI badges, deduplicated Plotly charts, SQL viewer, CSV export, Pin-to-Dashboard, and dataset-aware recommended inquiry cards. |
| **💻 SQL Architect** | [sql_architect.py](sql_architect.py) | Standalone SQL engineering workspace — write, explain, optimize, or debug complex SQL (CTEs, window functions, pivoting, cohorts) across dialects (`SQLite`, `PostgreSQL`, `MySQL`, etc.) with AST validation, execution step-by-step logic, and indexing tips. |
| **📊 Dashboards** | [enterprise_dashboard.py](enterprise_dashboard.py), [dashboard_generator.py](dashboard_generator.py), [react_dashboard_renderer.py](react_dashboard_renderer.py) | Full enterprise BI hub containing: **Executive Overview** (8 live KPIs + Dynamic KPI selector), **Dataset-Aware Business Intelligence** (auto-detects revenue/sales/profit/cost/customer/product/region/category without inventing metrics), **3D Bento Executive Suite** with dynamic slicers & multiple color themes, **Data Visualization Center** (Plotly + PNG export + drill-down), **Database Structure Explorer**, **Data Quality Center** (clickable metric explanations), **AI Intelligence & Ask Your Dashboard**, **Database Health**, and **Query Analytics** (backed by persistent audit logs). |

### Intelligence & Automation

| Module | File | What It Does |
|---|---|---|
| **🔬 Root Cause Analysis** | [analytics_engine.py](analytics_engine.py) | Decomposes KPI increases/drops between Baseline and Current windows across up to 6 categorical dimensions using exact `pandas` aggregations (`sum`, `mean`, `count`). Ranks top positive drivers and negative drags with Delta, Change %, Contribution %, and grounded AI narrative. |
| **📈 1-Click Forecasting** | [analytics_engine.py](analytics_engine.py) | Daily / Weekly / Monthly time-series forecasting with **Holt-Winters Seasonal / Holt Damped Exponential Smoothing** (`statsmodels`) and **Ridge Trend + Fourier Seasonal** models, 95% confidence bands, Holdout **MAPE %** backtest accuracy (when ≥ 8 periods), $R^2$ score, and detrended Z-score anomaly detection ($\|Z\| \ge 2.0$). |
| **🔔 Slack & Email Alerts** | [alerts_manager.py](alerts_manager.py) | Automated rule-based alerts triggered by SQL KPI thresholds, plus one-click ad-hoc dispatch from Chat, Dashboards, RCA, and Reports via **Slack Webhooks** and **SMTP Email** (with HTML dashboard attachments). |
| **📑 Business Reports** | [report_generator.py](report_generator.py), [scheduled_reports.py](scheduled_reports.py) | Generates dataset-aware executive reports on a Pearl White document surface with supporting SQL exhibits, interactive charts, **HTML (Print-to-PDF)** & **Markdown** downloads, plus a **Scheduled Automated Reports** panel ready for GitHub Actions cron execution. |

### Data & Governance

| Module | File | What It Does |
|---|---|---|
| **📖 Business Glossary** | [workspace_store.py](workspace_store.py) | Semantic Layer where teams define official KPI formulas and business definitions (e.g., *Net Revenue*, *Active Customer*). Active terms are automatically injected into `agent.py` SQL prompts for consistent answers across the organization. |
| **🔖 Audit Log & Bookmarks** | [workspace_store.py](workspace_store.py) | Cross-refresh SQLite store (`data/app_audit.db`) persisting every Analyst Chat, SQL Architect, and Ask Your Dashboard query (prompt, SQL, status, latency ms, tables used) plus searchable/exportable **CSV audit logs** and **Saved Workspace Bookmarks**. |
| **🧹 Data Health & EDA** | [data_cleaner_eda.py](data_cleaner_eda.py) | Automated data profiler computing **Health Score (0–100)**, missingness, exact duplicates, string-encoded numbers, unstandardized headers, constant columns, and IQR outliers — with **1-Click Auto-Clean & Sync** back into the active database replica. |
| **🗄️ Schema Explorer** | [db_manager.py](db_manager.py) | Introspects all tables, columns, data types, primary keys, foreign key relationships, row counts, and table previews across any connected database engine. |
| **🛡️ Guardrails** | [sql_validator.py](sql_validator.py), [auth_manager.py](auth_manager.py) | Interactive SQL Attack Sandbox testing blocked mutations (`DROP`, `DELETE`, `UPDATE`, `PRAGMA`, `ATTACH`, multi-statement injections), plus live **Streamlit Deployment & Security Status** (API key source, Login Gate state, persisted audit count). |
| **🎯 Benchmark** | [test_suite.py](test_suite.py) | Automated 40-question evaluation matrix measuring execution accuracy and domain-level pass rates (`test_results.json`). |

---

## 🛡️ Security, Guardrails & Zero-Hallucination Design

1. **Least-Privilege Read-Only Execution:**
   - **SQLite:** Read-only URI enforcement.
   - **PostgreSQL:** `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;`.
   - **MySQL:** `SET SESSION TRANSACTION READ ONLY;`.
2. **AST-Level SQL Validation (`sqlglot`):**
   - Permits **only** `SELECT` / `UNION` / read-only subqueries (`ALLOWED_SQL_TYPES = {"SELECT"}`).
   - Blocks stacked multi-statement semicolons, `PRAGMA`, `ATTACH`, and nested DML/DDL.
   - Auto-injects safety `LIMIT` clauses (`DEFAULT_ROW_LIMIT = 100`, `MAX_ROW_LIMIT = 1000`).
3. **Zero-Hallucination Grounding:**
   - Prompts are strictly grounded in live introspected schema + active Business Glossary terms.
   - Unanswerable questions trigger a clean guard notice rather than fabricating tables, columns, or numbers.
   - RCA, Data Quality, and Forecasting compute exact statistics in `pandas`/`statsmodels`/`scikit-learn` before the LLM writes executive commentary.
4. **Backend-Only Secrets:**
   - Zero hardcoded API keys in source code. `config.py` resolves all secrets from environment variables, `.env`, or **Streamlit Secrets (`st.secrets`)**.
   - `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, `data/uploads/`, and runtime state files.

---

## 🎨 Brand Design System & Theming

Designed with a commercial SaaS visual identity and complete **Dark / Light Mode** switching in the sidebar:

| Role | Color | Hex |
|---|---|---|
| Primary Dark Background | Ink Navy | `#101827` |
| Deep Surface / Backdrop | Deep Navy | `#0B1220` |
| Primary Light / Typography | Pearl White | `#F5F3EF` |
| Primary Accent / Active CTA | Electric Coral | `#FF5B55` |
| AI & Intelligent Insights | Soft Blue | `#63B8FF` |
| Verified / Positive Metrics | Emerald Green | `#35C99A` |
| Forecasting & Analytics | Lavender | `#A78BFA` |

---

## 🧰 Tech Stack

- **Frontend / App Framework:** Streamlit, Custom CSS Design System, Plotly, Standalone HTML/JS Bento Renderer
- **AI / LLM:** Google Gemini (`google-genai`)
- **SQL & Data Engineering:** SQLAlchemy, `sqlglot` AST Parser, SQLite, PostgreSQL (`psycopg2-binary`), MySQL (`pymysql`), `openpyxl`, Pandas, NumPy
- **Forecasting & Analytics:** `statsmodels` (Holt-Winters / Exponential Smoothing), `scikit-learn` (Ridge + Fourier Seasonal Regression)
- **Notifications & Automation:** Slack Incoming Webhooks, SMTP Email (`smtplib`), GitHub Actions Cron
- **Auth & Persistence:** PBKDF2-SHA256 (`hashlib` + `hmac`), SQLite (`data/app_audit.db`)

---

## 📁 Project Structure

```text
AI RAG Data Agent/
├── .github/
│   └── workflows/
│       └── scheduled_reports.yml   # GitHub Actions cron for automated reports
├── .streamlit/
│   ├── config.toml                 # Brand-synced Streamlit dark theme & upload config
│   └── secrets.toml.example        # Template for Streamlit Cloud Secrets
├── data/
│   └── ecommerce.db                # Default sample SQLite database (5,000 orders)
├── docs/
│   └── screenshots/                # Place README screenshots here
├── app.py                          # Main Streamlit SaaS application & navigation router
├── config.py                       # Env / .env / st.secrets loader & SQL limits
├── auth_manager.py                 # Optional PBKDF2 login & role gate
├── workspace_store.py              # Persistent SQLite audit log, bookmarks, glossary & schedules
├── agent.py                        # Text-to-SQL agent, glossary grounding & self-correction
├── sql_validator.py                # sqlglot AST validator & read-only guardrails
├── sql_architect.py                # Standalone complex SQL engineering assistant
├── db_manager.py                   # Multi-engine DB connector & schema introspector
├── enterprise_dashboard.py         # Dataset-aware dashboard metrics, outliers & query telemetry
├── dashboard_generator.py          # Preset & dynamic AI dashboard builder + slicers
├── react_dashboard_renderer.py     # 3D Bento HTML/CSS/JS dashboard renderer & themes
├── analytics_engine.py             # Root Cause Analysis & 1-Click Forecasting engine
├── report_generator.py             # Executive business report builder (HTML/MD/charts)
├── scheduled_reports.py            # Headless CLI runner for recurring report delivery
├── alerts_manager.py               # Slack & SMTP email alert engine
├── data_cleaner_eda.py             # Automated EDA profiler & 1-click data cleaning studio
├── schema.py                       # Default e-commerce schema & few-shot grounding prompts
├── setup_database.py               # Synthetic e-commerce database generator
├── test_suite.py                   # 40-question automated accuracy benchmark
├── test_results.json               # Saved benchmark results (40/40 = 100%)
├── requirements.txt                # Python dependencies
├── .gitignore                      # Protects secrets, uploads & runtime state
└── README.md
```

---

## 🚀 Quick Start (Local Setup)

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd "<your-repo-name>"
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your **Google Gemini API Key**:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
MODEL_NAME=gemini-3.1-flash-lite-preview

# Optional Alerts Integration
SLACK_WEBHOOK_URL=
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=
SMTP_PASSWORD=
ALERT_EMAIL_FROM=
ALERT_EMAIL_TO=
```

### 4. (Optional) Regenerate Default Sample Database
The bundled `data/ecommerce.db` is already included. To regenerate it from scratch:
```bash
python setup_database.py
```

### 5. Launch the Application
```bash
streamlit run app.py
```

---

## 🔐 Optional Login & Role Gate

Local workspaces open immediately without requiring login. To protect a public or company deployment:

1. Generate a secure PBKDF2-SHA256 password hash:
   ```bash
   python -c "import auth_manager; print(auth_manager.hash_password('YourStrongPassword'))"
   ```
2. Add the hash and enable `APP_AUTH_ENABLED` in `.streamlit/secrets.toml` (or Streamlit Cloud Secrets):
   ```toml
   APP_AUTH_ENABLED = true

   [auth_users.admin]
   name = "Administrator"
   role = "Admin"
   password_hash = "pbkdf2_sha256$..."
   ```

---

## ☁️ Streamlit Community Cloud Deployment

1. Push the repository to GitHub (a **private repository** is recommended for internal company use).
2. Visit [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repository, branch (`main`), and main file path (`app.py`).
4. Open **Advanced Settings → Secrets** and paste your keys using `.streamlit/secrets.toml.example` as a guide.
5. Click **Deploy**.

> **Note:** Streamlit Community Cloud free tier uses an ephemeral filesystem and lower RAM limits than local machines; for large CSVs (>200 MB) or persistent multi-user storage, connect a remote PostgreSQL/MySQL database or deploy on a container host.

---

## 🗓️ Scheduled Automated Reports (GitHub Actions)

Enable recurring report delivery via `.github/workflows/scheduled_reports.yml`:
1. Add your `GOOGLE_API_KEY`, `SMTP_*`, and `SLACK_WEBHOOK_URL` values under **GitHub Repository → Settings → Secrets and variables → Actions**.
2. Adjust the `cron` expression in `.github/workflows/scheduled_reports.yml` (default: every Monday at `09:00 UTC`).
3. Or run manually anytime:
   ```bash
   python scheduled_reports.py --run-due
   ```

---

## 🎯 Benchmark Evaluation

Automated evaluation across 40 verified business questions (`test_results.json`):

- **Passed:** `40 / 40` (**100.0% execution accuracy**)
- **Last Recorded Run:** `2026-11-26`

Re-run the benchmark anytime:
```bash
python test_suite.py reference
```

---

## ⚖️ License

MIT License — free to use for enterprise analytics teams, learning, and portfolio showcases.
