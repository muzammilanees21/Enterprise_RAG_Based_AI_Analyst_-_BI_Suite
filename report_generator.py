"""Executive Business Report Generator — Multi-Query Synthesis & Publication-Grade Document Generation.

Generates comprehensive, data-backed executive business reports:
- Executive Quarterly / Annual Business Review
- Financial Health & Profit Margin Analysis
- Customer Segmentation & Cohort Retention Audit
- Operations, Fulfillment & Return Rate Diagnostics
- Custom Ad-hoc Corporate Report on any business topic

Exports to:
- Interactive Executive HTML Document with print-to-PDF CSS styling
- Structured Markdown report (.md)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from google import genai

from config import MODEL_NAME
from db_manager import get_active_currency_info, get_active_db_manager
from sql_validator import extract_sql_from_response, validate_sql


@dataclass
class ReportQueryArtifact:
    """An analytical query and result executed for the report."""
    title: str
    sql: str
    df: pd.DataFrame
    insights: str = ""
    chart_type: str = "bar"  # "bar", "line", "area", "pie", "table"
    x_col: Optional[str] = None
    y_col: Optional[str] = None


@dataclass
class BusinessReport:
    """A generated corporate business report."""
    report_type: str
    title: str
    generated_at: str
    author: str
    executive_summary: str
    key_metrics_summary: Dict[str, Any]
    artifacts: List[ReportQueryArtifact]
    markdown_content: str
    html_content: str
    status: str = "success"
    error: Optional[str] = None


REPORT_TEMPLATES = {
    "executive_review": {
        "title": "Executive Performance & Business Health Review",
        "objective": "A comprehensive executive review covering overall volume, revenue trends, top revenue contributors, and segment health.",
        "default_questions": [
            "What is total revenue, total orders, and average order value?",
            "What are monthly revenue trends over the recorded period?",
            "What are the top 5 revenue-generating categories or products?",
            "What is the distribution of orders by status (delivered, cancelled, returned, pending)?",
        ],
    },
    "financial_margins": {
        "title": "Financial Health & Product Profit Margin Audit",
        "objective": "An in-depth margin and cost breakdown evaluating profitability by brand and payment method cost impact.",
        "default_questions": [
            "What is the overall profit margin and total cost versus revenue?",
            "What is the profit margin for each brand ranked from highest to lowest?",
            "What is the total discount amount and discount rate across orders?",
            "What is the revenue breakdown across payment methods?",
        ],
    },
    "customer_retention": {
        "title": "Customer Lifetime Value & Segment Retention Strategy",
        "objective": "A customer-centric growth audit analyzing customer segmentation, repeat purchase velocity, and regional distribution.",
        "default_questions": [
            "How many customers are in each segment and what is their average spend?",
            "What is the repeat customer rate (customers who placed more than 1 order)?",
            "What are the top 5 cities with the highest customer concentration?",
            "What is the monthly customer acquisition rate?",
        ],
    },
    "operations_supply_chain": {
        "title": "Operations, Fulfillment & Logistics Diagnostic Report",
        "objective": "A supply chain diagnostic evaluating order fulfillment times, return rates, and stock-out risks.",
        "default_questions": [
            "How many orders are currently pending, processing, or shipped?",
            "What is the average delivery turnaround time in days for delivered orders?",
            "Which categories have the highest return rate percentage?",
            "Which active products currently have zero or critically low stock?",
        ],
    },
}


def _call_gemini(prompt: str, system_instruction: str, api_key: Optional[str] = None) -> str:
    """Helper to query Gemini with retry."""
    from agent import _call_genai_with_retry, _get_client
    client = _get_client(api_key)
    return _call_genai_with_retry(
        client=client,
        model=MODEL_NAME,
        contents=prompt,
        config={
            "system_instruction": system_instruction,
            "temperature": 0.2,
            "max_output_tokens": 4096,
        },
    )


def get_dataset_report_templates(
    db_manager=None,
    api_key: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return report templates tailored to the active connected database/dataset.

    For Default E-Commerce DB, returns pre-tuned retail templates.
    For ANY custom DB or uploaded CSV (Hospital, HR, Finance, Logistics, etc.),
    dynamically synthesizes 4 domain-specific report templates with tailored SQL questions.
    """
    mgr = db_manager or get_active_db_manager()
    if mgr.config.custom_name == "Default E-Commerce DB" and mgr.config.db_type == "sqlite":
        return REPORT_TEMPLATES

    schema = mgr.introspect_schema()
    if not schema:
        return {
            "general_overview": {
                "title": f"Executive Overview ({mgr.config.custom_name})",
                "objective": "Comprehensive overview of records, key numeric totals, and categorical distributions.",
                "default_questions": [
                    "Show overall record counts and key numeric summary statistics",
                    "Show top categories or groups by volume",
                    "Show time-based trends if date columns exist",
                    "Show top 10 highest-value records",
                ],
            }
        }

    schema_lines = []
    for t_name, t_info in list(schema.items())[:12]:
        cols = [f"{c.name} ({c.data_type})" for c in t_info.columns[:12]]
        schema_lines.append(f"Table '{t_name}' ({t_info.row_count} rows): {', '.join(cols)}")
    schema_summary = "\n".join(schema_lines)

    prompt = (
        f"Dataset / Database Name: {mgr.config.custom_name} (Dialect: {mgr.dialect})\n"
        f"Schema:\n{schema_summary}\n\n"
        "You are a Chief Data Officer. Design EXACTLY 4 domain-specific Executive Business Report templates "
        "tailored strictly to this dataset's domain (e.g., Healthcare/Hospital, HR/Workforce, Banking/Finance, Education, Logistics, Sales, etc.).\n"
        "Return strictly valid JSON as a dictionary mapping 4 snake_case keys to objects with:\n"
        "- title: Crisp executive report title matching the dataset domain\n"
        "- objective: 1-sentence strategic objective\n"
        "- default_questions: Array of EXACTLY 4 quantitative analytical questions answerable via SQL from the schema above\n\n"
        "Respond ONLY with the JSON object."
    )

    try:
        raw = _call_gemini(prompt, "You are a Chief Data Officer. Output only valid JSON.", api_key)
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
        match = re.search(r"\{[\s\S]*\}", cleaned)
        parsed = json.loads(match.group(0) if match else cleaned)
        if isinstance(parsed, dict) and len(parsed) >= 2:
            valid_templates: Dict[str, Dict[str, Any]] = {}
            for k, v in list(parsed.items())[:4]:
                if isinstance(v, dict) and "title" in v and "default_questions" in v:
                    valid_templates[str(k)] = {
                        "title": str(v["title"]),
                        "objective": str(v.get("objective", "")),
                        "default_questions": [str(q) for q in v.get("default_questions", [])[:4]],
                    }
            if valid_templates:
                return valid_templates
    except Exception:
        pass

    # Deterministic schema-aware fallback if LLM fails
    tables = list(schema.values())
    t0 = max(tables, key=lambda t: t.row_count)
    num_cols = [c.name for c in t0.columns if any(k in c.data_type.lower() for k in ("int", "num", "real", "float", "double", "dec"))]
    cat_cols = [c.name for c in t0.columns if c.name not in num_cols and not c.name.lower().endswith("_id")]
    metric = num_cols[0] if num_cols else "records"
    dim = cat_cols[0] if cat_cols else t0.columns[0].name
    return {
        "domain_executive_review": {
            "title": f"Executive Performance Audit — {mgr.config.custom_name}",
            "objective": f"Analyze macro KPIs, top {dim} contributors, and distribution of {metric} in {t0.name}.",
            "default_questions": [
                f"What are the total counts and average/sum of {metric} in {t0.name}?",
                f"What are the top 10 {dim} groups by {metric} in {t0.name}?",
                f"Show the distribution breakdown across {dim} in {t0.name}",
                f"What are the top 10 highest records in {t0.name} ordered by {metric}?",
            ],
        },
        "domain_quality_outliers": {
            "title": f"Operational Breakdown & Concentration Report — {mgr.config.custom_name}",
            "objective": f"Evaluate segment concentration, anomalies, and key drivers across {t0.name}.",
            "default_questions": [
                f"Compare average {metric} across top {dim} categories",
                f"How many distinct values exist per {dim}?",
                f"Show summary totals across {t0.name}",
                f"Identify the top 5 and bottom 5 groups by {metric}",
            ],
        },
    }


def _infer_artifact_chart(df: pd.DataFrame, question_title: str) -> tuple[str, Optional[str], Optional[str]]:
    """Infer the best chart visualization type and axes for a report query DataFrame."""
    if df is None or df.empty or len(df.columns) < 2 or len(df) < 2:
        return "table", None, None

    num_cols = [
        c for c in df.select_dtypes(include=["number"]).columns
        if not c.lower().endswith("_id") and c.lower() != "id"
    ]
    non_num_cols = [c for c in df.columns if c not in num_cols]
    if not num_cols:
        return "table", None, None

    y_col = num_cols[0]
    x_col = non_num_cols[0] if non_num_cols else df.columns[0]
    xl = str(x_col).lower()
    qt = question_title.lower()

    if any(k in xl for k in ("date", "month", "year", "week", "day", "time", "period")) or any(k in qt for k in ("trend", "monthly", "over time", "pace")):
        return "area", x_col, y_col
    if len(df) <= 6 and any(k in qt for k in ("distribution", "share", "breakdown", "status", "proportion", "payment")):
        return "pie", x_col, y_col
    return "bar", x_col, y_col


def generate_business_report(
    report_type: str = "executive_review",
    custom_objective: str = "",
    author: str = "AI Lead Analyst",
    api_key: Optional[str] = None,
    templates_override: Optional[Dict[str, Dict[str, Any]]] = None,
) -> BusinessReport:
    """Generate a multi-query executive business report tailored to ANY database."""
    mgr = get_active_db_manager()
    schema_prompt = mgr.generate_dynamic_schema_prompt()
    active_templates = templates_override or get_dataset_report_templates(db_manager=mgr, api_key=api_key)

    # Determine template
    if report_type in active_templates:
        tmpl = active_templates[report_type]
        title = tmpl["title"]
        objective = tmpl["objective"]
        questions = tmpl["default_questions"]
    elif report_type in REPORT_TEMPLATES and mgr.config.custom_name == "Default E-Commerce DB":
        tmpl = REPORT_TEMPLATES[report_type]
        title = tmpl["title"]
        objective = tmpl["objective"]
        questions = tmpl["default_questions"]
    else:
        obj_clean = (custom_objective or f"Comprehensive executive analysis for {mgr.config.custom_name}").strip()
        title = f"Executive Report: {obj_clean[:55]}" + ("..." if len(obj_clean) > 55 else "")
        objective = obj_clean
        # Generate 4 dynamic questions tailored to the custom objective and schema
        q_gen_prompt = (
            f"{schema_prompt}\n\n"
            f"The executive wants a report with this objective (may be in English, Roman Urdu, or Urdu): \"{objective}\".\n"
            "Formulate EXACTLY 4 specific, quantitative analytical business questions answerable with SQL from the schema above.\n"
            "Output them as a JSON list of 4 strings: [\"question 1\", \"question 2\", \"question 3\", \"question 4\"]."
        )
        try:
            q_res = _call_gemini(q_gen_prompt, "You are a Chief Data Officer. Respond only with valid JSON.", api_key)
            match = re.search(r"\[[\s\S]*?\]", q_res)
            if match:
                questions = json.loads(match.group(0))[:4]
            else:
                questions = ["Show total volume and metrics", "Show top dimensions", "Show time distribution", "Show categorical breakdown"]
        except Exception:
            questions = ["Show summary counts and totals", "Show top 10 items", "Show trends over time", "Show status breakdown"]

    # Execute all report questions
    artifacts: List[ReportQueryArtifact] = []
    compiled_data_text = []

    for i, q in enumerate(questions, 1):
        # Generate SQL for each question
        sql_gen_prompt = (
            f"{schema_prompt}\n\n"
            f"Generate an optimized {mgr.dialect.upper()} query to answer this report question:\n"
            f"\"{q}\"\n"
            "CRITICAL: When grouping by a category/dimension/period, ALWAYS use GROUP BY so labels are unique.\n"
            "Output ONLY the SQL inside a ```sql block."
        )
        try:
            llm_sql_text = _call_gemini(sql_gen_prompt, "You are a Principal Database Architect. Write only SELECT statements.", api_key)
            raw_sql = extract_sql_from_response(llm_sql_text)
            if raw_sql:
                val = validate_sql(raw_sql, dialect=mgr.dialect)
                if val.is_valid:
                    df, _ = mgr.execute_query(val.sql)
                    ctype, cx, cy = _infer_artifact_chart(df, q)
                    artifacts.append(
                        ReportQueryArtifact(
                            title=q,
                            sql=val.sql,
                            df=df,
                            chart_type=ctype,
                            x_col=cx,
                            y_col=cy,
                        )
                    )
                    preview = df.head(10).to_string(index=False)
                    compiled_data_text.append(f"### Analytical Module {i}: {q}\n**SQL:** `{val.sql}`\n**Data:**\n```\n{preview}\n```\n")
        except Exception:
            continue

    if not artifacts:
        return BusinessReport(
            report_type=report_type,
            title=title,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            author=author,
            executive_summary="Report generation failed because queries could not be executed.",
            key_metrics_summary={},
            artifacts=[],
            markdown_content="# Report Generation Failed",
            html_content="<p>Failed to generate report.</p>",
            status="error",
            error="Could not compile query artifacts for this database.",
        )

    # Now ask Gemini to synthesize the full publication-grade document
    curr_info = get_active_currency_info(mgr)
    curr_sym = curr_info["symbol"]
    synthesis_prompt = f"""
# Report Objective: {title}
**Objective Context:** {objective}
**Date:** {date.today().isoformat()}
**Target Audience:** Executive Leadership, Board of Directors, Operating Partners.
**Active Currency:** {curr_info['label']}

Below are the empirical data findings extracted from the active enterprise database:

{"".join(compiled_data_text)}

Write a publication-ready Executive Business Report.
ZERO HALLUCINATION & CURRENCY RULES:
- Cite ONLY exact numbers, percentages, categories, and rows returned in the Analytical Modules above.
- NEVER invent missing figures, fabricated benchmarks, or unqueried KPIs. If something was not queried, omit it or mark it as "Not Measured in Dataset".
- CURRENCY FORMATTING: Format ALL monetary amounts using `{curr_sym}` (e.g., `{curr_sym}125,000.00`). NEVER use `$` if the active currency is PKR.

Follow this EXACT Markdown structure:

# {title}
**Prepared By:** {author} | **Published:** {datetime.now().strftime('%B %d, %Y')} | **Data Source:** Verified Read-Only Production Replica

## 1. Executive Summary
(A concise, authoritative 3-paragraph executive overview summarizing the primary macro trends, key monetary amounts using `{curr_sym}` / percentages, and overall state of affairs).

## 2. Strategic KPI Matrix
(Create a high-impact Markdown table summarizing the 4-6 most vital metrics discovered in the data with Metric Name, Current Figure, Benchmark/Context, and Status [Healthy / Watch / Critical]).

## 3. In-Depth Operational & Financial Analysis
(Organize into structured subsections addressing each of the core findings. Interpret the numbers analytically—discuss root causes, concentration risks, and performance drivers).

## 4. Anomaly & Risk Register
(List 3 critical operational, margin, or customer churn risks identified in the data with Severity Level [High / Medium / Low] and Evidence).

## 5. Strategic Recommendations & Action Plan
(Provide an actionable roadmap with clear timelines:
- **Immediate (30 Days):** Tactical interventions
- **Medium-Term (60–90 Days):** Process & margin optimization
- **Long-Term (12 Months):** Strategic growth levers)
"""

    report_markdown = _call_gemini(
        prompt=synthesis_prompt,
        system_instruction="You are a Senior Engagement Manager at a top-tier management consultancy (McKinsey / BCG). Write rigorous, quantitative, authoritative business reports.",
        api_key=api_key,
    )

    # Convert markdown to executive print-ready HTML (with embedded Chart.js visual exhibits)
    report_html = _render_report_html(title, author, report_markdown, artifacts=artifacts, currency_symbol=curr_sym)

    # Extract high-level summary
    summary_match = re.search(r"## 1\. Executive Summary\s*([\s\S]*?)(?=## 2|\Z)", report_markdown)
    exec_summary = summary_match.group(1).strip() if summary_match else "Executive report compiled successfully from active database records."

    return BusinessReport(
        report_type=report_type,
        title=title,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        author=author,
        executive_summary=exec_summary,
        key_metrics_summary={},
        artifacts=artifacts,
        markdown_content=report_markdown,
        html_content=report_html,
        status="success",
    )


def _render_report_html(
    title: str,
    author: str,
    markdown_content: str,
    artifacts: Optional[List[ReportQueryArtifact]] = None,
    currency_symbol: str = "$",
) -> str:
    """Render a styled, print-to-PDF ready HTML report with embedded Chart.js visual exhibits."""
    import html as html_lib
    from react_dashboard_renderer import deduplicate_chart_dataframe

    body_html = markdown_content
    body_html = re.sub(r"^# (.*?)$", r"<h1>\1</h1>", body_html, flags=re.MULTILINE)
    body_html = re.sub(r"^## (.*?)$", r"<h2>\1</h2>", body_html, flags=re.MULTILINE)
    body_html = re.sub(r"^### (.*?)$", r"<h3>\1</h3>", body_html, flags=re.MULTILINE)
    body_html = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", body_html)
    body_html = re.sub(r"\*(.*?)\*", r"<em>\1</em>", body_html)

    lines = body_html.split("\n")
    in_table = False
    in_list = False
    html_lines = []
    for line in lines:
        stripped = line.strip()
        if "|" in line:
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            if not in_table:
                in_table = True
                html_lines.append("<div class='table-container'><table>")
            if re.match(r"^\|?[\s\-:|]+\|?$", line):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            row_tag = "th" if "th" not in "".join(html_lines[-2:]) and in_table else "td"
            cell_html = "".join([f"<{row_tag}>{c}</{row_tag}>" for c in cells])
            html_lines.append(f"<tr>{cell_html}</tr>")
        elif stripped.startswith(("- ", "* ", "• ")):
            if in_table:
                in_table = False
                html_lines.append("</table></div>")
            if not in_list:
                in_list = True
                html_lines.append("<ul>")
            html_lines.append(f"<li>{stripped[2:].strip()}</li>")
        else:
            if in_table:
                in_table = False
                html_lines.append("</table></div>")
            if in_list:
                in_list = False
                html_lines.append("</ul>")
            if stripped:
                if stripped.startswith(("<h1", "<h2", "<h3")):
                    html_lines.append(stripped)
                else:
                    html_lines.append(f"<p>{line}</p>")
    if in_table:
        html_lines.append("</table></div>")
    if in_list:
        html_lines.append("</ul>")

    formatted_body = "\n".join(html_lines)

    chart_cards_html: List[str] = []
    chart_configs: List[Dict[str, Any]] = []
    for idx, art in enumerate(artifacts or []):
        if art.chart_type == "table" or art.df is None or art.df.empty or not art.x_col or not art.y_col:
            continue
        clean_df = deduplicate_chart_dataframe(art.df, art.x_col, art.y_col, chart_type=art.chart_type)
        if clean_df.empty:
            continue
        cid = f"rep_chart_{idx}"
        labels = [str(v) for v in clean_df[art.x_col].tolist()]
        values = [round(float(v), 2) for v in pd.to_numeric(clean_df[art.y_col], errors="coerce").fillna(0.0).tolist()]
        chart_configs.append({
            "id": cid,
            "type": art.chart_type,
            "labels": labels,
            "values": values,
            "yLabel": str(art.y_col).replace("_", " ").title(),
        })
        chart_cards_html.append(f"""
        <div class="chart-box">
            <div class="chart-title">{html_lib.escape(art.title)}</div>
            <div style="height:240px; position:relative;"><canvas id="{cid}"></canvas></div>
        </div>
        """)

    charts_section_html = ""
    if chart_cards_html:
        charts_section_html = f"""
        <h2>6. Visual Data Exhibits</h2>
        <div class="chart-grid">
            {''.join(chart_cards_html)}
        </div>
        """

    charts_json = json.dumps(chart_configs)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{html_lib.escape(title)}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    body {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        line-height: 1.65;
        color: #1e293b;
        background-color: #f8fafc;
        padding: 40px 20px;
        margin: 0;
    }}
    .report-card {{
        max-width: 960px;
        margin: 0 auto;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05);
        padding: 50px 64px;
    }}
    .report-header {{
        border-bottom: 2px solid #0ea5e9;
        padding-bottom: 20px;
        margin-bottom: 32px;
    }}
    h1 {{ font-size: 2.1rem; font-weight: 800; color: #0f172a; margin: 0 0 8px 0; letter-spacing: -0.02em; }}
    .meta-tag {{ color: #64748b; font-size: 0.88rem; font-weight: 600; }}
    h2 {{ font-size: 1.35rem; font-weight: 700; color: #0f172a; margin-top: 34px; margin-bottom: 14px; border-bottom: 1px solid #f1f5f9; padding-bottom: 8px; }}
    h3 {{ font-size: 1.12rem; font-weight: 600; color: #334155; margin-top: 22px; margin-bottom: 10px; }}
    p, li {{ color: #334155; font-size: 0.98rem; margin-bottom: 10px; }}
    ul {{ padding-left: 22px; margin-bottom: 16px; }}
    .table-container {{ overflow-x: auto; margin: 20px 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
    th {{ background: #f1f5f9; color: #1e293b; font-weight: 600; text-align: left; padding: 11px 14px; border: 1px solid #cbd5e1; }}
    td {{ padding: 10px 14px; border: 1px solid #e2e8f0; color: #334155; }}
    tr:nth-child(even) {{ background-color: #f8fafc; }}
    .chart-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-top: 18px; }}
    .chart-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; page-break-inside: avoid; }}
    .chart-title {{ font-size: 0.92rem; font-weight: 700; color: #0f172a; margin-bottom: 10px; }}
    code {{ font-family: 'JetBrains Mono', monospace; background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 0.85em; color: #0369a1; }}
    @media print {{
        body {{ background: #ffffff; padding: 0; }}
        .report-card {{ box-shadow: none; border: none; padding: 0; max-width: 100%; }}
    }}
</style>
</head>
<body>
<div class="report-card">
    <div class="report-header">
        <div class="meta-tag">CONFIDENTIAL & PRIVILEGED · EXECUTIVE BUSINESS INTELLIGENCE</div>
        <div class="meta-tag">Generated by AI Data Analyst Agent</div>
    </div>
    {formatted_body}
    {charts_section_html}
</div>
<script>
const REP_CHARTS = {charts_json};
const PAL = ['#0284C7', '#6366F1', '#10B981', '#F59E0B', '#EC4899', '#8B5CF6', '#14B8A6', '#F43F5E'];
if (typeof Chart !== 'undefined') {{
  REP_CHARTS.forEach((c) => {{
    const el = document.getElementById(c.id);
    if (!el) return;
    const isPie = c.type === 'pie';
    const isLine = c.type === 'line' || c.type === 'area';
    new Chart(el.getContext('2d'), {{
      type: isPie ? 'doughnut' : (isLine ? 'line' : 'bar'),
      data: {{
        labels: c.labels,
        datasets: [{{
          label: c.yLabel,
          data: c.values,
          backgroundColor: isPie ? PAL : (isLine ? 'rgba(2, 132, 199, 0.16)' : '#0284C7'),
          borderColor: isPie ? '#ffffff' : '#0284C7',
          borderWidth: 2,
          fill: c.type === 'area',
          tension: 0.35,
          borderRadius: 6
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: isPie, position: 'bottom' }} }}
      }}
    }});
  }});
}}
</script>
</body>
</html>"""


