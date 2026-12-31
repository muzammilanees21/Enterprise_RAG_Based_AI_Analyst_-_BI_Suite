"""Standalone Complex SQL Architect — Schema-Optional, Multi-Dialect SQL Generator & Optimizer.

Generates, optimizes, and explains production-grade complex SQL queries (CTEs, Window Functions,
Cohort Retention, Rolling Windows, RFM Segmentation, Self-Joins, Pivots) purely from natural language
WITHOUT requiring any live database connection.
"""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import sqlglot
from sqlglot import exp

from agent import _call_genai_with_retry, _get_client
from config import MODEL_NAME


DIALECT_MAP: Dict[str, str] = {
    "PostgreSQL": "postgres",
    "MySQL": "mysql",
    "SQLite": "sqlite",
    "Snowflake": "snowflake",
    "BigQuery": "bigquery",
    "SQL Server (T-SQL)": "tsql",
    "Oracle": "oracle",
}

COMPLEX_SQL_PRESETS: Dict[str, str] = {
    "📈 MoM Growth + 3-Month Rolling Revenue (CTEs + LAG)": (
        "Calculate monthly net revenue, 3-month rolling revenue average, previous month revenue, "
        "and Month-over-Month (MoM) growth percentage using CTEs and window functions."
    ),
    "🏆 Top 3 Products Per Category (DENSE_RANK)": (
        "Rank products within each category by total revenue using DENSE_RANK() and return only "
        "the top 3 products per category along with their % share of category revenue."
    ),
    "🔄 Customer Cohort Retention Matrix": (
        "Group customers by their first purchase month (signup/acquisition cohort) and calculate "
        "month-0, month-1, month-2, and month-3 retention rates in percentage."
    ),
    "💎 RFM Customer Segmentation": (
        "Compute Recency (days since last order), Frequency (order count), and Monetary (total spend) "
        "for every customer, score them into 1-5 quintiles using NTILE(5), and label segments (Champions, Loyal, At Risk)."
    ),
    "🔥 Consecutive Activity Streak (Gaps & Islands)": (
        "Find users who placed orders or logged in on 3 or more consecutive days/months using the "
        "ROW_NUMBER() gaps-and-islands technique."
    ),
    "🛒 Market Basket Co-Occurrence (Self-Join)": (
        "Identify the top 10 pairs of products most frequently bought together in the same order "
        "without duplicate mirrored pairs."
    ),
}


@dataclass
class SQLArchitectResult:
    """Output of the Standalone Complex SQL Architect."""
    status: str = "success"
    error: Optional[str] = None
    mode: str = "generate"  # "generate", "optimize", "explain"
    dialect_label: str = "PostgreSQL"
    sql: str = ""
    explanation_summary: str = ""
    step_by_step: List[str] = field(default_factory=list)
    performance_tips: List[str] = field(default_factory=list)
    assumed_schema: str = ""
    detected_patterns: List[str] = field(default_factory=list)
    ast_valid: bool = True
    ast_note: str = ""


def _inspect_sql_ast(sql: str, dialect_code: str) -> tuple[bool, str, List[str]]:
    """Verify multi-dialect syntax with sqlglot and extract advanced SQL patterns used."""
    patterns: List[str] = []
    if not sql.strip():
        return False, "Empty SQL generated.", patterns

    try:
        parsed_list = sqlglot.parse(sql, read=dialect_code)
        if not parsed_list or parsed_list[0] is None:
            return False, "Could not parse SQL statement.", patterns
        tree = parsed_list[0]

        if list(tree.find_all(exp.CTE)):
            patterns.append("CTEs (WITH)")
        if list(tree.find_all(exp.Window)):
            patterns.append("Window Functions (OVER)")
        if list(tree.find_all(exp.Join)):
            patterns.append(f"Joins ({len(list(tree.find_all(exp.Join)))})")
        if list(tree.find_all(exp.Subquery)):
            patterns.append("Subqueries")
        if list(tree.find_all(exp.Group)):
            patterns.append("GROUP BY Aggregations")
        if list(tree.find_all(exp.Case)):
            patterns.append("Conditional CASE Logic")
        if list(tree.find_all(exp.Union)):
            patterns.append("UNION / Set Ops")
        if list(tree.find_all(exp.Having)):
            patterns.append("HAVING Filter")

        if not patterns:
            patterns.append("Standard SELECT")

        # Pretty-format SQL if cleanly parsed (preserve original if formatting fails)
        return True, f"AST Syntax Verified ({dialect_code.upper()})", patterns
    except Exception as exc:
        return False, f"AST Parser Note ({dialect_code.upper()}): {exc}", patterns


def run_sql_architect(
    question: str,
    dialect_label: str = "PostgreSQL",
    custom_schema: str = "",
    complexity_level: str = "Advanced (CTEs + Window Functions)",
    mode: str = "generate",  # "generate" | "optimize" | "explain"
    existing_sql: str = "",
    api_key: Optional[str] = None,
) -> SQLArchitectResult:
    """Generate, optimize, or explain complex SQL without any database connection."""
    dialect_code = DIALECT_MAP.get(dialect_label, "postgres")

    schema_block = (
        f"Provided Schema / DDL Context:\n```\n{custom_schema.strip()}\n```"
        if custom_schema.strip()
        else (
            "No custom schema was provided. Design clean, industry-standard table & column names "
            "(e.g., orders, order_items, customers, products, transactions, events) appropriate for the question, "
            "and briefly list the assumed tables/columns."
        )
    )

    if mode == "optimize":
        task_instruction = textwrap.dedent(f"""\
            MODE: OPTIMIZE & REFACTOR SQL
            Analyze and rewrite the following {dialect_label} SQL query to be cleaner, faster, sargable, and production-grade.
            - Replace correlated subqueries or repeated scans with CTEs and Window Functions where beneficial.
            - Avoid SELECT *, handle NULL division safely (NULLIF), and recommend exact composite indexes.
            {f'Extra Goal / Context: {question}' if question.strip() else ''}

            Original SQL:
            ```sql
            {existing_sql.strip()}
            ```
        """)
    elif mode == "explain":
        task_instruction = textwrap.dedent(f"""\
            MODE: EXPLAIN COMPLEX SQL STEP-BY-STEP
            Analyze the following {dialect_label} SQL query and explain its exact execution logic clearly.
            Keep the original SQL cleanly formatted in the `sql` field (fixing minor indentation only if needed),
            and provide a thorough clause-by-clause breakdown in `step_by_step` plus any edge-case warnings in `performance_tips`.

            SQL to Explain:
            ```sql
            {existing_sql.strip()}
            ```
        """)
    else:
        task_instruction = textwrap.dedent(f"""\
            MODE: GENERATE COMPLEX PRODUCTION SQL
            Write a complete, production-ready {dialect_label} SQL query solving this requirement:
            "{question.strip()}"

            Target Complexity / Style: {complexity_level}
            Requirements:
            - Strictly valid {dialect_label} ({dialect_code}) syntax.
            - Use clean, well-indented multi-line formatting with descriptive aliases.
            - Handle edge cases cleanly (NULLIF for division by zero, COALESCE where appropriate, tie-handling).
            - Use CTEs (`WITH ...`) and Window Functions (`OVER (...)`, `LAG`, `DENSE_RANK`, `NTILE`, etc.) when solving multi-step analytics.
        """)

    prompt = textwrap.dedent(f"""\
        You are a Principal Database Architect & Staff Analytics Engineer (master of PostgreSQL, MySQL, Snowflake, BigQuery, T-SQL, Oracle, SQLite).
        {schema_block}

        {task_instruction}

        Multilingual Language Rule (CRITICAL):
        - The user may write their requirement in English, Roman Urdu (e.g. "har category ke top 3 products nikalo"), or Urdu script (اردو).
        - Understand the exact requirement regardless of language and ALWAYS write valid, clean {dialect_label} SQL in `sql`.
        - Write `explanation_summary`, `step_by_step`, and `performance_tips` in the SAME language the user wrote their question in!
          (If Roman Urdu -> reply in clear Roman Urdu; if Urdu script -> reply in clear Urdu script; if English -> reply in English.)

        Return strictly valid JSON with EXACTLY these keys:
        {{
          "sql": "Complete cleanly formatted SQL query as a string (no markdown code fences inside the JSON string)",
          "explanation_summary": "2-3 crisp sentences summarizing what the query computes and its architectural approach (in the user's language).",
          "step_by_step": [
            "Step 1 (CTE / Clause name): Clear explanation of what this stage computes (in the user's language)",
            "Step 2: ..."
          ],
          "performance_tips": [
            "Recommended index (e.g. CREATE INDEX ...) or optimization note 1 (in the user's language)",
            "Edge-case / scalability note 2"
          ],
          "assumed_schema": "Brief summary of tables/columns used (or 'Matched provided schema')"
        }}
    """)

    try:
        client = _get_client(api_key)
        raw = _call_genai_with_retry(
            client=client,
            model=MODEL_NAME,
            contents=prompt,
            config={
                "system_instruction": "You are a Principal SQL Architect. Respond ONLY with valid JSON.",
                "temperature": 0.15,
                "max_output_tokens": 3000,
            },
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
        match = re.search(r"\{[\s\S]*\}", cleaned)
        payload = json.loads(match.group(0) if match else cleaned)

        sql_out = str(payload.get("sql", "")).strip()
        sql_out = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql_out, flags=re.IGNORECASE).strip()

        ast_ok, ast_note, patterns = _inspect_sql_ast(sql_out, dialect_code)

        return SQLArchitectResult(
            status="success",
            mode=mode,
            dialect_label=dialect_label,
            sql=sql_out,
            explanation_summary=str(payload.get("explanation_summary", "")).strip(),
            step_by_step=[str(x) for x in payload.get("step_by_step", [])],
            performance_tips=[str(x) for x in payload.get("performance_tips", [])],
            assumed_schema=str(payload.get("assumed_schema", "")).strip(),
            detected_patterns=patterns,
            ast_valid=ast_ok,
            ast_note=ast_note,
        )
    except Exception as exc:
        return SQLArchitectResult(
            status="error",
            mode=mode,
            dialect_label=dialect_label,
            error=f"SQL Architect generation failed: {exc}",
        )
