"""Enterprise AI Data Analyst Agent — orchestrates LLM, SQL validation, execution, and self-correction.

Flow:
  1. Ambiguity detection with 1-click clarification pills.
  2. Grounded SQL generation via Gemini (system prompt + schema + few-shot).
  3. AST-level SQL validation with sqlglot (SELECT-only, LIMIT enforcement, dangerous pattern blocking).
  4. Execution on a Least-Privilege Read-Only SQLite connection.
  5. Automatic self-correction loop (up to 2 retries with compiler/db error feedback).
  6. Multi-dimensional analytics output: Executive Summary, Key KPI Metric Badges, Actionable Insights,
     Smart Auto-Chart recommendation, and Follow-up suggestions.
"""

from __future__ import annotations

import os
import re
import sqlite3
import textwrap
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Optional, Any

import pandas as pd
from google import genai

from config import (
    DATABASE_PATH,
    GOOGLE_API_KEY,
    MAX_CORRECTION_ATTEMPTS,
    MODEL_NAME,
    FALLBACK_MODELS,
)
from db_manager import get_active_currency_info, get_active_db_manager, DatabaseManager
from schema import get_schema_prompt
from sql_validator import (
    AstMetadata,
    ValidationResult,
    extract_sql_from_response,
    validate_sql,
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class KeyMetric:
    """An executive KPI badge extracted from query results."""
    label: str
    value: str
    subtext: str = ""


@dataclass
class ClarificationDetail:
    """Ambiguity notification with 1-click selectable options."""
    trigger: str
    prompt: str
    options: list[str]


@dataclass
class AgentResponse:
    """Enterprise-grade response from the AI Data Analyst."""
    question: str
    sql: Optional[str] = None
    validated_sql: Optional[str] = None
    validation_message: str = ""
    result_df: Optional[pd.DataFrame] = None
    executive_summary: str = ""
    key_metrics: list[KeyMetric] = field(default_factory=list)
    insights: list[str] = field(default_factory=list)
    error: Optional[str] = None
    attempts: int = 0
    clarification: Optional[ClarificationDetail] = None
    chart_type: Optional[str] = None  # "bar", "line", "pie", "area", "table"
    chart_x: Optional[str] = None
    chart_y: Optional[str] = None
    corrections: list[str] = field(default_factory=list)
    ast_meta: AstMetadata = field(default_factory=AstMetadata)
    security_checks: dict[str, bool] = field(default_factory=dict)
    latency_ms: float = 0.0
    execution_time_ms: float = 0.0
    suggested_followups: list[str] = field(default_factory=list)
    is_unanswerable: bool = False

    @property
    def success(self) -> bool:
        return self.result_df is not None and self.error is None and not self.is_unanswerable


# ---------------------------------------------------------------------------
# Ambiguity & Clarification System
# ---------------------------------------------------------------------------

AMBIGUITY_RULES: list[dict[str, Any]] = [
    {
        "pattern": r"\blast month\b",
        "trigger": "last month",
        "prompt": "How should 'last month' be filtered?",
        "options": [
            "Order Date (Standard)",
            "Delivery Date",
            "Calendar Month (Previous Month)",
        ],
    },
    {
        "pattern": r"\b(revenue|sales)\b",
        "trigger": "revenue calculation",
        "prompt": "How should revenue be calculated?",
        "options": [
            "Net Revenue (Excl. Cancelled & Returned orders)",
            "Gross Revenue (All orders included)",
            "Delivered Orders Only",
        ],
    },
    {
        "pattern": r"\bprofit\b",
        "trigger": "profit definition",
        "prompt": "Which profit formula would you like to use?",
        "options": [
            "Product Margin: SUM(Price - Cost) * Quantity",
            "Net Margin: Total Amount - Discounts - Cost",
        ],
    },
    {
        "pattern": r"\b(best|top product)\b",
        "trigger": "ranking criteria",
        "prompt": "What metric defines 'best / top product'?",
        "options": [
            "Highest Total Revenue ($)",
            "Highest Units Sold (Volume)",
            "Highest Customer Rating (Stars)",
        ],
    },
]


def detect_ambiguity(question: str) -> Optional[ClarificationDetail]:
    """Detect if the user question has ambiguous e-commerce business definitions (Default DB only)."""
    mgr = get_active_db_manager()
    if mgr.config.custom_name != "Default E-Commerce DB":
        return None
    for rule in AMBIGUITY_RULES:
        if re.search(rule["pattern"], question, re.IGNORECASE):
            return ClarificationDetail(
                trigger=rule["trigger"],
                prompt=rule["prompt"],
                options=rule["options"],
            )
    return None


# ---------------------------------------------------------------------------
# Multi-Engine Read-only Database Engine
# ---------------------------------------------------------------------------

def execute_query(sql: str) -> tuple[pd.DataFrame, float]:
    """Execute a validated SQL query in read-only mode across any connected database."""
    mgr = get_active_db_manager()
    return mgr.execute_query(sql)


def explain_query_plan(sql: str) -> pd.DataFrame:
    """Run EXPLAIN query plan appropriate for the active dialect."""
    mgr = get_active_db_manager()
    clean_sql = sql.rstrip(";").strip()
    explain_sql = f"EXPLAIN QUERY PLAN {clean_sql}" if mgr.dialect == "sqlite" else f"EXPLAIN {clean_sql}"
    try:
        df, _ = mgr.execute_query(explain_sql)
        return df
    except Exception as exc:
        return pd.DataFrame([{"detail": f"Could not explain query: {exc}"}])


# ---------------------------------------------------------------------------
# Database Schema & Diagnostic Helpers
# ---------------------------------------------------------------------------

DEFAULT_PERSONA_PROMPTS: dict[str, list[str]] = {
    "💼 Chief Executive (CFO / CEO)": [
        "What were last month's top 5 products by revenue?",
        "Show me the monthly revenue trend for 2025",
        "What is the average order value by customer segment?",
        "What is the profit margin for each brand?",
    ],
    "📈 Growth & CMO (Customers & Retention)": [
        "Who are the top 10 customers by total spending?",
        "How many new customers signed up each month in 2025?",
        "What is the customer repeat purchase rate?",
        "Which categories have the most reviews and highest ratings?",
    ],
    "📦 Supply Chain & COO (Inventory & Returns)": [
        "Which categories have the highest return rate?",
        "How many orders are currently pending or processing?",
        "What is the average delivery time in days for delivered orders?",
        "Which active products have zero stock right now?",
    ],
    "🔎 Technical SQL Architect": [
        "What are the top 3 payment methods by volume and revenue?",
        "Compare revenue between Credit Card and PayPal orders",
        "What is the order cancellation rate overall?",
        "What are the top 5 most reviewed products?",
    ],
}


def get_dataset_recommended_inquiries(
    persona: str = "💼 Chief Executive (CFO / CEO)",
    db_manager: Optional[DatabaseManager] = None,
    api_key: Optional[str] = None,
    count: int = 4,
) -> list[str]:
    """Dynamically generate domain-specific recommended inquiries adapted to the connected dataset.
    
    If default e-commerce DB is active, returns pre-tuned persona questions.
    If a custom DB (Postgres, MySQL, SQLite, or uploaded CSV) is active, introspects tables & columns
    and asks Gemini to generate tailored analytical inquiries for that specific domain and persona.
    """
    mgr = db_manager or get_active_db_manager()

    # Fast path for default e-commerce dataset
    if mgr.config.custom_name == "Default E-Commerce DB" and mgr.config.db_type == "sqlite":
        return DEFAULT_PERSONA_PROMPTS.get(
            persona,
            DEFAULT_PERSONA_PROMPTS["💼 Chief Executive (CFO / CEO)"]
        )[:count]

    # Inspect schema of custom connected dataset
    schema_dict = mgr.introspect_schema()
    if not schema_dict:
        return [
            "Show summary statistics for the dataset",
            "What are the top records by count?",
            "Show me a breakdown of all tables",
            "Analyze overall distribution of data",
        ]

    # Build schema summary
    schema_lines = []
    for t_name, t_info in list(schema_dict.items())[:15]:
        col_names = [c.name for c in t_info.columns[:10]]
        schema_lines.append(f"Table '{t_name}' ({t_info.row_count} rows): columns [{', '.join(col_names)}]")
    schema_summary = "\n".join(schema_lines)

    prompt = textwrap.dedent(f"""\
        You are an elite Chief Data Analyst and Business Intelligence Architect.
        A user has connected a business dataset to the analytics platform:
        Dataset / Database: {mgr.config.custom_name} (Dialect: {mgr.dialect})
        Executive Persona: {persona}

        Schema Information:
        {schema_summary}

        Generate exactly {count} realistic, high-impact business and analytical questions tailored specifically to the tables and columns of this dataset for this persona.
        
        Guidelines:
        1. Adapt strictly to the dataset's domain (e.g. healthcare, HR, finance, sales, logistics, telecom, education).
        2. Questions must be answerable from the schema provided.
        3. Keep each question punchy, natural, and under 14 words.
        4. Return ONLY the {count} questions, one per line. Do NOT include numbers, bullet points, quotes, or introductory text.
    """)

    try:
        client = _get_client(api_key)
        raw_text = _call_genai_with_retry(
            client=client,
            model=MODEL_NAME,
            contents=prompt,
            config={"temperature": 0.4, "max_output_tokens": 300},
        )
        lines = [
            re.sub(r"^[\d\.\-\*\•\s]+", "", l).strip().strip('"').strip("'")
            for l in raw_text.splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        inquiries = [l for l in lines if len(l) > 8][:count]
        if len(inquiries) >= 2:
            return inquiries
    except Exception:
        pass

    # Heuristic fallback if LLM offline or returned sparse response
    heuristic_inquiries = []
    tables = list(schema_dict.values())
    for t in tables[:count]:
        num_cols = [c.name for c in t.columns if any(k in c.data_type.lower() for k in ["int", "num", "real", "float", "double"])]
        metric = num_cols[0] if num_cols else "records"
        heuristic_inquiries.append(f"What are the top 10 {t.name} ordered by {metric}?")
    while len(heuristic_inquiries) < count:
        heuristic_inquiries.append(f"Show total count and distribution for {tables[0].name}")
    return heuristic_inquiries[:count]


def get_database_stats() -> dict[str, Any]:
    """Retrieve database summary statistics for the active connected database."""
    mgr = get_active_db_manager()
    summary = mgr.get_database_summary_stats()
    # Add exists flag
    summary["exists"] = True
    return summary


def get_table_details(table_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return columns info and 10 preview rows for a table from the active database."""
    mgr = get_active_db_manager()
    schema_dict = mgr.introspect_schema()

    cols_data = []
    if table_name in schema_dict:
        t_info = schema_dict[table_name]
        for idx, c in enumerate(t_info.columns, 1):
            cols_data.append({
                "#": idx,
                "Column": c.name,
                "Type": c.data_type,
                "Not Null": not c.is_nullable,
                "Default": c.default or "",
                "Primary Key": c.is_primary_key,
            })
    schema_df = pd.DataFrame(cols_data) if cols_data else pd.DataFrame(columns=["#", "Column", "Type", "Not Null", "Default", "Primary Key"])

    # Preview rows
    try:
        preview_df, _ = mgr.execute_query(f"SELECT * FROM {table_name} LIMIT 10")
    except Exception:
        preview_df = pd.DataFrame()

    return schema_df, preview_df


# ---------------------------------------------------------------------------
# LLM Integration via Google GenAI SDK
# ---------------------------------------------------------------------------

def _get_api_key(override_key: Optional[str] = None) -> str:
    """Resolve API key from parameter, environment, Streamlit Secrets, or config."""
    if override_key and override_key.strip():
        return override_key.strip()
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st
        if "GOOGLE_API_KEY" in st.secrets:
            sec_key = str(st.secrets["GOOGLE_API_KEY"]).strip()
            if sec_key:
                return sec_key
    except Exception:
        pass
    return (GOOGLE_API_KEY or "").strip()


def _get_client(override_key: Optional[str] = None) -> genai.Client:
    """Instantiate a Google GenAI client with resolved key."""
    api_key = _get_api_key(override_key)
    if not api_key:
        raise ValueError(
            "Google API Key is not set. Add GOOGLE_API_KEY in Streamlit Community Cloud "
            "Settings -> Secrets (or in your local .env file)."
        )
    return genai.Client(api_key=api_key)


SYSTEM_INSTRUCTION_ECOMMERCE = textwrap.dedent("""\
    You are an elite Lead Data Analyst and SQL Architect for an e-commerce enterprise.
    Your mission is to transform business questions into optimized, correct SQLite SQL.

    Multilingual Support:
    - The user may ask questions in English, Roman Urdu (e.g., "pichle mahine ke top 5 products kya thay", "kitne orders cancel hue"), or Urdu script (اردو).
    - Understand the user's intent accurately regardless of language and write clean SQL matching the schema.

    Zero-Hallucination & Honesty Rules:
    - Use ONLY exact table names and column names present in the provided schema. NEVER invent tables or columns.
    - If the user's question asks about metrics, entities, or topics that DO NOT exist and CANNOT be derived from the provided schema (or asks general non-database trivia), DO NOT guess or fabricate SQL. Instead, reply ONLY with:
      `[CANNOT_ANSWER: concise explanation in the user's language of what is missing and which tables/columns ARE available]`

    Strict SQL Rules:
    1. Write ONLY valid SQLite SQL statements.
    2. You are restricted to SELECT queries only. NEVER generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, or PRAGMA.
    3. Always exclude Cancelled and Returned orders from revenue and sales metrics:
       `o.status NOT IN ('Cancelled', 'Returned')` unless the question explicitly asks about them.
    4. For date filtering in SQLite, use `strftime('%Y-%m', date_col)` or `date('now', '-1 month')`.
    5. Always assign clean, human-readable column aliases (e.g., `SUM(oi.subtotal) AS total_revenue`).
    6. CRITICAL FOR CHARTS & SUMMARIES: When aggregating by category, brand, region, status, product, or time period, ALWAYS use `GROUP BY` with `SUM(...)`/`COUNT(...)`/`AVG(...)` (and `TRIM(...)` if needed) so every returned group label is strictly UNIQUE with ZERO duplicate rows.
    7. For ranked questions ("top 5", "highest", "sab se zyada"), always add `ORDER BY ... DESC LIMIT N`.
    8. Wrap the exact SQL query in a ```sql code block.
    9. Below the code block, write a concise 1-sentence analytical reason.
""")

SYSTEM_INSTRUCTION_GENERIC = textwrap.dedent("""\
    You are an elite Lead Data Analyst and SQL Architect.
    Your mission is to transform business questions into optimized, accurate read-only SQL tailored to the exact connected database dialect and schema.

    Multilingual Support:
    - The user may ask questions in English, Roman Urdu, or Urdu script (اردو).
    - Understand the exact analytical intent regardless of language and generate valid SQL for the connected schema.

    Zero-Hallucination & Honesty Rules:
    - Use ONLY exact table names and column names present in the provided schema. NEVER invent tables or columns.
    - If the user's question asks about metrics, entities, or topics that DO NOT exist and CANNOT be derived from the provided schema (or asks general non-database trivia), DO NOT guess or fabricate SQL. Instead, reply ONLY with:
      `[CANNOT_ANSWER: concise explanation in the user's language of what is missing and which tables/columns ARE available]`

    Strict SQL Rules:
    1. Write ONLY valid read-only SELECT queries matching the target SQL dialect.
    2. NEVER generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, or PRAGMA.
    3. Use ONLY exact table and column names present in the provided schema.
    4. Always assign clean, human-readable column aliases (e.g., `SUM(amount) AS total_amount`).
    5. CRITICAL FOR CHARTS & SUMMARIES: Whenever comparing categories, segments, regions, statuses, entities, or time periods, ALWAYS aggregate with `GROUP BY` and `SUM(...)` / `COUNT(...)` / `AVG(...)` so each label/group appears ONLY ONCE (zero duplicate category rows).
    6. For ranked questions ("top 5", "highest", "sab se zyada"), always add `ORDER BY ... DESC LIMIT N`.
    7. Wrap the exact SQL query in a ```sql code block.
    8. Below the code block, write a concise 1-sentence analytical reason.
""")

SYSTEM_INSTRUCTION = SYSTEM_INSTRUCTION_ECOMMERCE


def _call_genai_with_retry(client: genai.Client, model: str, contents: str, config: dict, max_retries: int = 2) -> str:
    """Call Gemini API with automatic model failover and backoff for high-demand spikes."""
    models_to_try = [model] + [m for m in FALLBACK_MODELS if m != model]
    last_exc = None
    for candidate_model in models_to_try:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                )
                return response.text or ""
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                if "503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                # If 404 or other non-transient error, try next candidate model immediately
                break
    raise last_exc


def _generate_sql(
    question: str,
    error_context: str = "",
    clarification_choice: str = "",
    history: list[dict[str, str]] | None = None,
    api_key: Optional[str] = None,
) -> str:
    """Generate SQL from natural language with few-shot prompting and dynamic schema grounding."""
    client = _get_client(api_key)
    mgr = get_active_db_manager()

    # Dynamic schema grounding:
    # If using default e-commerce db, use rich few-shot grounding
    is_default_ecom = mgr.config.custom_name == "Default E-Commerce DB" and mgr.config.db_type == "sqlite"
    if is_default_ecom:
        schema_prompt = get_schema_prompt()
        sys_inst = SYSTEM_INSTRUCTION_ECOMMERCE
    else:
        schema_prompt = mgr.generate_dynamic_schema_prompt()
        sys_inst = SYSTEM_INSTRUCTION_GENERIC

    context_parts = [schema_prompt]
    try:
        from workspace_store import build_glossary_prompt_context
        glossary_ctx = build_glossary_prompt_context()
        if glossary_ctx:
            context_parts.append(glossary_ctx)
    except Exception:
        pass

    if history:
        context_parts.append("\n## Conversation Context")
        for turn in history[-4:]:
            context_parts.append(f"- {turn['role'].upper()}: {turn['content']}")

    context_parts.append(f"\n## Current Question\n{question}")

    if clarification_choice:
        context_parts.append(f"\nUser Clarification Choice: {clarification_choice}")

    if error_context:
        context_parts.append(
            f"\n\n### Self-Correction Triggered\n"
            f"The previous query failed with this error:\n{error_context}\n"
            "Analyze the schema carefully, fix the syntax/logic error, and return the corrected SQL in a ```sql block."
        )
    else:
        context_parts.append(
            f"\nToday's date is {date.today().isoformat()}.\n"
            f"Target Database Dialect: {mgr.dialect.upper()}.\n"
            f"Generate the optimal {mgr.dialect.upper()} query to answer the question."
        )

    user_content = "\n\n".join(context_parts)
    return _call_genai_with_retry(
        client=client,
        model=MODEL_NAME,
        contents=user_content,
        config={
            "system_instruction": sys_inst,
            "temperature": 0.1,
            "max_output_tokens": 2048,
        },
    )


NARRATIVE_INSTRUCTION = textwrap.dedent("""\
    You are an Executive Data Storyteller. Convert tabular SQL results into an executive briefing.

    Language Rule (CRITICAL):
    - Respond in the SAME language the user used in their question!
    - If the question is in Roman Urdu (e.g., "pichle mahine...", "kya...", "kitne..."), write the Executive Summary, Key Insights, and Follow-up Questions in natural, clear Roman Urdu.
    - If the question is in Urdu script (اردو), write the Executive Summary, Key Insights, and Follow-up Questions in clear Urdu script.
    - If the question is in English, write in crisp executive English.

    Zero-Hallucination Rule (CRITICAL):
    - ONLY state exact numbers, percentages, categories, and entity names directly visible in the SQL Result Preview above.
    - NEVER invent, estimate, extrapolate, or assume any figure that does not appear in the query result.
    - Keep chart column names (`x_col`, `y_col`) strictly matching the exact column names returned by the query.

    Format your response with the following sections (keep exact English markdown headings `### Executive Summary`, `### Key Insights`, `### Chart Recommendation`, `### Follow-up Questions` for parsing):
    
    ### Executive Summary
    (2-3 high-impact sentences answering the user's question directly with key findings in the user's language).
    
    ### Key Insights
    - Bullet point with metric and business implication
    - Bullet point with trend or observation
    - Bullet point with recommendation or flag
    
    ### Chart Recommendation
    End with EXACTLY one of these tags (always keep exact column names from the query result):
    [CHART:bar | x_col | y_col]
    [CHART:line | x_col | y_col]
    [CHART:pie | x_col | y_col]
    [CHART:table]
    
    ### Follow-up Questions
    Provide 3 relevant, highly specific follow-up questions the executive might ask next (in the user's language):
    [FOLLOWUP: question 1]
    [FOLLOWUP: question 2]
    [FOLLOWUP: question 3]
""")


def _generate_narrative(
    question: str,
    sql: str,
    df: pd.DataFrame,
    api_key: Optional[str] = None,
) -> tuple[str, list[str], Optional[dict[str, str]], list[str]]:
    """Synthesize results into executive summary, insights, chart config, and follow-ups."""
    if df.empty:
        return (
            "The query executed successfully but returned 0 records matching your criteria. "
            "Consider widening the date range or checking filter conditions.",
            ["No data matched the current query filters."],
            None,
            ["Show recent orders across all statuses", "Show product catalog overview"],
        )

    # Format result sample for LLM
    preview = df.head(15).to_string(index=False)
    if len(df) > 15:
        preview += f"\n... ({len(df)} total rows returned)"

    curr_info = get_active_currency_info()
    curr_hint = (
        f"Active Dataset Currency: {curr_info['label']} (ALWAYS format monetary amounts using `{curr_info['symbol']}` e.g. `{curr_info['symbol']}12,500.00`; NEVER use `$` if currency is PKR)."
    )

    client = _get_client(api_key)
    prompt = (
        f"User Question: \"{question}\"\n"
        f"{curr_hint}\n\n"
        f"SQL Query Executed:\n```sql\n{sql}\n```\n\n"
        f"Query Result Preview:\n```\n{preview}\n```\n\n"
        f"Columns: {', '.join(df.columns.tolist())}\n"
        f"Total Rows: {len(df)}"
    )

    text = _call_genai_with_retry(
        client=client,
        model=MODEL_NAME,
        contents=prompt,
        config={
            "system_instruction": NARRATIVE_INSTRUCTION,
            "temperature": 0.2,
            "max_output_tokens": 1500,
        },
    )

    # Parse chart recommendation
    chart_config = None
    chart_match = re.search(r"\[CHART:(\w+)(?:\s*\|\s*([^|]+)\s*\|\s*([^\]]+))?\]", text)
    if chart_match:
        ctype = chart_match.group(1).lower()
        cx = chart_match.group(2).strip() if chart_match.group(2) else (df.columns[0] if len(df.columns) > 0 else "")
        cy = chart_match.group(3).strip() if chart_match.group(3) else (df.columns[1] if len(df.columns) > 1 else "")
        chart_config = {"type": ctype, "x": cx, "y": cy}
        text = text.replace(chart_match.group(0), "")

    # Parse follow-ups
    followups = []
    for f_match in re.finditer(r"\[FOLLOWUP:\s*([^\]]+)\]", text):
        followups.append(f_match.group(1).strip())
        text = text.replace(f_match.group(0), "")

    # Extract insights
    insights = []
    insights_section = re.search(r"### Key Insights\s*([\s\S]*?)(?=###|\Z)", text)
    if insights_section:
        for line in insights_section.group(1).strip().split("\n"):
            line = line.strip()
            if line.startswith(("-", "*", "•")):
                insights.append(line.lstrip("-*• ").strip())

    # Extract executive summary
    summary = ""
    summary_match = re.search(r"### Executive Summary\s*([\s\S]*?)(?=###|\Z)", text)
    if summary_match:
        summary = summary_match.group(1).strip()
    else:
        summary = text.split("###")[0].strip() or "Analysis completed successfully."

    return summary, insights, chart_config, followups[:3]


def _is_count_col(col_name: str) -> bool:
    cl = col_name.lower()
    return any(k in cl for k in (
        "count", "orders", "customers", "items", "units", "quantity", "qty",
        "records", "users", "products", "reviews", "patients", "doctors",
        "employees", "transactions", "volume", "days", "day", "tenure",
        "age", "years", "months", "weeks", "hours", "stock", "rank",
    ))


def _is_currency_col(col_name: str) -> bool:
    cl = col_name.lower()
    if any(k in cl for k in ("pct", "rate", "percent", "ratio", "days", "day", "tenure", "rating", "score", "age", "years")):
        return False
    if _is_count_col(cl) and not any(k in cl for k in ("revenue", "amount", "spend", "subtotal", "profit", "discount", "bill", "salary", "value", "price", "cost")):
        return False
    return any(k in cl for k in ("revenue", "sales", "amount", "price", "cost", "spending", "spend", "subtotal", "profit", "discount", "bill", "salary", "budget", "aov", "order_value"))


def _format_metric_number(col_name: str, val: Any, currency_symbol: Optional[str] = None) -> str:
    import numbers
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        return str(val)
    num = float(val)
    cl = col_name.lower()
    if _is_currency_col(cl):
        sym = currency_symbol if currency_symbol is not None else get_active_currency_info()["symbol"]
        return f"{sym}{num:,.2f}"
    if any(k in cl for k in ("pct", "rate", "percent", "margin")):
        return f"{num:,.1f}%"
    if _is_count_col(cl) or num.is_integer():
        return f"{int(round(num)):,}"
    return f"{num:,.1f}"


def _extract_key_metrics(df: pd.DataFrame, currency_symbol: Optional[str] = None) -> list[KeyMetric]:
    """Automatically extract executive KPI badges from the dataframe."""
    metrics: list[KeyMetric] = []
    if df.empty:
        return metrics
    sym = currency_symbol if currency_symbol is not None else get_active_currency_info()["symbol"]

    # If single row result (common for aggregated KPIs)
    if len(df) == 1:
        row = df.iloc[0]
        for col in df.columns[:4]:
            val = row[col]
            if pd.isna(val):
                continue
            formatted = _format_metric_number(col, val, currency_symbol=sym)
            metrics.append(KeyMetric(label=col.replace("_", " ").title(), value=formatted))
        return metrics

    # If multiple rows, provide dataset summary badges
    metrics.append(KeyMetric(label="Records Returned", value=f"{len(df):,}"))
    numeric_cols = [c for c in df.select_dtypes(include=["number"]).columns if not c.lower().endswith("_id") and c.lower() != "id"]
    if len(numeric_cols) > 0:
        first_num = numeric_cols[0]
        clean_name = first_num.replace("_", " ").title()
        cl = first_num.lower()
        is_rate_or_avg = any(k in cl for k in ("avg", "mean", "rate", "pct", "percent", "margin", "ratio", "rating", "score", "days"))

        if is_rate_or_avg:
            avg_val = float(df[first_num].mean())
            lbl = clean_name if clean_name.lower().startswith(("avg", "average")) else f"Average {clean_name}"
            metrics.append(KeyMetric(label=lbl, value=_format_metric_number(first_num, avg_val, currency_symbol=sym)))
        else:
            total_sum = float(df[first_num].sum())
            lbl = clean_name if clean_name.lower().startswith("total") else f"Total {clean_name}"
            metrics.append(KeyMetric(label=lbl, value=_format_metric_number(first_num, total_sum, currency_symbol=sym)))

    return metrics[:3]


# ---------------------------------------------------------------------------
# Core Agent Public API
# ---------------------------------------------------------------------------

def ask(
    question: str,
    skip_ambiguity: bool = False,
    clarification_choice: str = "",
    history: list[dict[str, str]] | None = None,
    api_key: Optional[str] = None,
) -> AgentResponse:
    """Execute the full end-to-end Text-to-SQL Agent workflow with self-correction."""
    overall_start = time.perf_counter()
    response = AgentResponse(question=question)

    # 1. Ambiguity Detection
    if not skip_ambiguity and not clarification_choice:
        ambiguity = detect_ambiguity(question)
        if ambiguity:
            response.clarification = ambiguity

    # 2. SQL Generation & Self-Correction Loop
    error_context = ""
    last_error = ""

    for attempt in range(1 + MAX_CORRECTION_ATTEMPTS):
        response.attempts = attempt + 1
        try:
            llm_text = _generate_sql(
                question=question,
                error_context=error_context,
                clarification_choice=clarification_choice,
                history=history,
                api_key=api_key,
            )
        except Exception as e:
            response.error = f"LLM Generation Error: {e}"
            response.latency_ms = (time.perf_counter() - overall_start) * 1000.0
            return response

        raw_sql = extract_sql_from_response(llm_text)
        cannot_match = re.search(r"\[CANNOT_ANSWER:\s*([\s\S]*?)\]", llm_text, re.IGNORECASE)
        if cannot_match and not raw_sql:
            response.is_unanswerable = True
            response.executive_summary = cannot_match.group(1).strip()
            response.latency_ms = (time.perf_counter() - overall_start) * 1000.0
            return response

        if not raw_sql:
            response.is_unanswerable = True
            response.executive_summary = (
                "I could not answer this question directly from the currently connected dataset schema. "
                + (llm_text.strip() if llm_text and len(llm_text.strip()) < 400 else "")
            )
            response.latency_ms = (time.perf_counter() - overall_start) * 1000.0
            return response

        response.sql = raw_sql

        # 3. AST SQL Validation & Schema Table Verification
        mgr = get_active_db_manager()
        validation: ValidationResult = validate_sql(raw_sql, dialect=mgr.dialect)
        response.validation_message = validation.message
        response.ast_meta = validation.ast_meta
        response.security_checks = validation.security_checks

        if not validation.is_valid:
            error_context = f"SQL Validation Rejection: {validation.message}\nSQL attempted: {raw_sql}"
            response.corrections.append(f"Attempt {attempt + 1}: AST Validation rejected — {validation.message}")
            last_error = validation.message
            continue

        # Verify referenced physical tables actually exist in active schema (prevents hallucinated table names)
        schema_tables_lower = {t.lower() for t in mgr.introspect_schema().keys()}
        try:
            import sqlglot
            from sqlglot import exp as _sg_exp
            parsed_tree = sqlglot.parse_one(validation.sql, read=mgr.dialect)
            cte_names = {c.alias_or_name.lower() for c in parsed_tree.find_all(_sg_exp.CTE) if c.alias_or_name}
            missing_tbls = [
                t for t in validation.ast_meta.tables_referenced
                if t.lower() not in schema_tables_lower and t.lower() not in cte_names
            ]
        except Exception:
            missing_tbls = []

        if missing_tbls:
            avail_list = ", ".join(sorted(mgr.introspect_schema().keys()))
            error_context = (
                f"Hallucinated Table Error: Tables {missing_tbls} do NOT exist in the database. "
                f"Available tables: {avail_list}. If the question cannot be answered from these tables, return [CANNOT_ANSWER: ...]."
            )
            response.corrections.append(f"Attempt {attempt + 1}: Blocked non-existent tables {missing_tbls}")
            last_error = f"Unknown table(s): {', '.join(missing_tbls)}"
            continue

        response.validated_sql = validation.sql

        # 4. Read-Only Database Execution
        try:
            df, exec_ms = execute_query(validation.sql)
            response.result_df = df
            response.execution_time_ms = exec_ms
            break
        except Exception as exc:
            last_error = str(exc)
            error_context = f"Database Execution Error: {last_error}\nSQL executed: {validation.sql}"
            response.corrections.append(f"Attempt {attempt + 1}: Execution failed — {last_error}")
            continue
    else:
        response.error = f"Failed to execute after {response.attempts} attempts. Last error: {last_error}"
        response.latency_ms = (time.perf_counter() - overall_start) * 1000.0
        return response

    # 5. Narrative Synthesis & Visual Intelligence
    try:
        summary, insights, chart_cfg, followups = _generate_narrative(
            question=question,
            sql=response.validated_sql,
            df=response.result_df,
            api_key=api_key,
        )
        response.executive_summary = summary
        response.insights = insights
        response.suggested_followups = followups
        if chart_cfg:
            response.chart_type = chart_cfg.get("type", "bar")
            response.chart_x = chart_cfg.get("x")
            response.chart_y = chart_cfg.get("y")
    except Exception as exc:
        response.executive_summary = (
            f"Query returned {len(response.result_df)} records. "
            f"(Narrative synthesis bypassed: {exc})"
        )

    # 6. Key Metrics
    response.key_metrics = _extract_key_metrics(response.result_df)
    response.latency_ms = (time.perf_counter() - overall_start) * 1000.0
    return response
