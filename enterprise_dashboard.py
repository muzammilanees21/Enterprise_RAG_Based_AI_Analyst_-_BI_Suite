"""Enterprise Dashboard Analytics & Intelligence Helper Module.

Computes real, dataset-aware metrics from the active DatabaseManager,
DataFrames, EDA diagnostics, and session query telemetry—without inventing
hardcoded values or altering any backend logic.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import text

from agent import _call_genai_with_retry, _get_client
from config import DATABASE_PATH, MODEL_NAME, UPLOADS_DIR
from data_cleaner_eda import EDAReport, generate_eda_report
from db_manager import DatabaseManager


BRAND_PALETTE = ["#FF5B55", "#63B8FF", "#35C99A", "#A78BFA", "#F59E0B", "#38BDF8"]


def apply_dashboard_plotly_theme(fig: go.Figure, is_light: bool = False, height: int = 380) -> go.Figure:
    """Apply Ink Navy + Pearl White + Electric Coral styling to Plotly charts."""
    paper_bg = "rgba(255, 255, 255, 0.98)" if is_light else "rgba(16, 24, 39, 0.88)"
    plot_bg = "rgba(245, 243, 239, 0.55)" if is_light else "rgba(11, 18, 32, 0.72)"
    font_color = "#101827" if is_light else "#F5F3EF"
    muted_color = "#475569" if is_light else "#8491A5"
    grid_color = "rgba(16, 24, 39, 0.08)" if is_light else "rgba(38, 52, 73, 0.70)"

    fig.update_layout(
        template="plotly_white" if is_light else "plotly_dark",
        height=height,
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font=dict(family="Inter, sans-serif", color=font_color, size=12),
        title_font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=font_color, size=15),
        hoverlabel=dict(
            bgcolor="#FFFFFF" if is_light else "#101827",
            bordercolor="#FF5B55",
            font_color=font_color,
        ),
        xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color, tickfont=dict(color=muted_color)),
        yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color, tickfont=dict(color=muted_color)),
    )
    return fig


def get_database_storage_size(mgr: DatabaseManager) -> Optional[str]:
    """Return actual database storage size string if determinable, else None."""
    try:
        if mgr.config.db_type in ("sqlite", "csv_upload"):
            path = mgr.config.sqlite_path
            if path and os.path.exists(path):
                size_bytes = os.path.getsize(path)
                if size_bytes >= 1024 * 1024:
                    return f"{size_bytes / (1024 * 1024):.2f} MB"
                return f"{size_bytes / 1024:.1f} KB"
        elif mgr.config.db_type == "postgres":
            with mgr.get_engine().connect() as conn:
                val = conn.execute(text("SELECT pg_database_size(current_database())")).scalar()
                if val is not None:
                    mb = float(val) / (1024 * 1024)
                    return f"{mb:.2f} MB"
        elif mgr.config.db_type == "mysql":
            with mgr.get_engine().connect() as conn:
                val = conn.execute(
                    text(
                        "SELECT SUM(data_length + index_length) "
                        "FROM information_schema.TABLES WHERE table_schema = DATABASE()"
                    )
                ).scalar()
                if val is not None:
                    mb = float(val) / (1024 * 1024)
                    return f"{mb:.2f} MB"
    except Exception:
        return None
    return None


def list_local_database_sources(mgr: DatabaseManager) -> List[Dict[str, str]]:
    """List Default DB, active connection, and any uploaded SQLite replicas in data/uploads."""
    sources: List[Dict[str, str]] = [
        {
            "label": "Default E-Commerce DB (SQLite)",
            "kind": "default",
            "path": str(DATABASE_PATH),
        }
    ]
    if mgr.config.custom_name != "Default E-Commerce DB":
        sources.append({
            "label": f"{mgr.config.custom_name} ({mgr.config.db_type.upper()} · Active)",
            "kind": "active",
            "path": str(mgr.config.sqlite_path or ""),
        })

    if UPLOADS_DIR.exists():
        for db_file in sorted(UPLOADS_DIR.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
            if str(db_file) != str(mgr.config.sqlite_path):
                sources.append({
                    "label": f"Uploaded Dataset ({db_file.stem})",
                    "kind": "sqlite_file",
                    "path": str(db_file),
                })
    return sources


def generate_dashboard_executive_summary(
    db_name: str,
    table_name: str,
    row_count: int,
    col_count: int,
    eda_rep: Optional[EDAReport],
    smart_insights: List[Dict[str, str]],
) -> str:
    """Synthesize a grounded executive briefing strictly from computed stats & insights."""
    quality_line = (
        f"Data Quality Score: {eda_rep.health_score}/100 ({eda_rep.health_grade}), "
        f"{eda_rep.missing_cells_percentage}% missing cells, {eda_rep.duplicate_rows_count} duplicate rows."
        if eda_rep
        else "Data quality metrics unavailable."
    )
    bullet_lines = "\n".join([f"- [{i['category']}] {i['title']} ({i['explanation']})" for i in smart_insights[:5]])
    prompt = (
        f"You are an Enterprise BI Executive Analyst.\n"
        f"Summarize the state of `{table_name}` inside `{db_name}` in 3 concise sentences using ONLY these verified facts.\n"
        f"Do NOT invent any numbers or business concepts not present below.\n"
        f"- Rows analyzed: {row_count:,}, Columns: {col_count}\n"
        f"- {quality_line}\n"
        f"Verified Findings:\n{bullet_lines or '- Clean tabular dataset ready for ad-hoc querying.'}\n"
    )
    try:
        client = _get_client()
        txt = _call_genai_with_retry(
            client=client,
            model=MODEL_NAME,
            contents=prompt,
            config={"temperature": 0.2, "max_output_tokens": 220},
        )
        if txt and len(txt.strip()) > 20:
            return txt.strip()
    except Exception:
        pass

    top_finding = smart_insights[0]["title"] if smart_insights else "schema structure verified and indexed for SQL analytics"
    return (
        f"Table `{table_name}` in `{db_name}` contains {row_count:,} active records across {col_count} columns. "
        f"{quality_line} Key automated finding: {top_finding}."
    )


def compute_session_query_analytics(session_state: Any, known_tables: List[str]) -> Dict[str, Any]:
    """Extract real AI query telemetry from persistent SQLite audit_logs + session state."""
    from workspace_store import list_audit_logs

    persisted_logs = []
    try:
        persisted_logs = list_audit_logs(limit=250)
    except Exception:
        persisted_logs = []

    successful = 0
    failed = 0
    exec_times: List[float] = []
    table_counts: Dict[str, int] = {}
    activity_rows: List[Dict[str, Any]] = []
    lower_table_map = {t.lower(): t for t in known_tables}

    if persisted_logs:
        # Use durable cross-refresh audit logs (ordered oldest->newest for chart seq)
        for idx, row in enumerate(reversed(persisted_logs), 1):
            ok = str(row.get("status", "Success")).lower() == "success"
            if ok:
                successful += 1
            else:
                failed += 1
            ex_ms = row.get("latency_ms")
            if ex_ms is not None and float(ex_ms) > 0:
                exec_times.append(float(ex_ms))
            sql_txt = str(row.get("sql_text") or "")
            used_tbls = row.get("tables_used") or []
            if not used_tbls and sql_txt:
                tokens = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", sql_txt.lower())
                used_tbls = list({lower_table_map[tok] for tok in tokens if tok in lower_table_map})
            for t_name in used_tbls:
                table_counts[t_name] = table_counts.get(t_name, 0) + 1
            activity_rows.append({
                "Seq": idx,
                "Timestamp": row.get("created_at", ""),
                "Type": row.get("source_module", "Analyst Chat"),
                "Prompt": str(row.get("prompt", ""))[:90],
                "Status": "Success" if ok else "Failed",
                "Latency (ms)": round(float(ex_ms), 1) if ex_ms else None,
                "Summary": str(row.get("summary", ""))[:110],
            })
        total_queries = len(persisted_logs)
    else:
        chat_hist = session_state.get("chat_history", []) or []
        sql_arch_hist = session_state.get("sql_architect_history", []) or []
        for idx, entry in enumerate(chat_hist, 1):
            resp = entry.get("response") if isinstance(entry, dict) else None
            q_text = str(entry.get("question") or entry.get("content") or "")[:90] if isinstance(entry, dict) else ""
            if resp is None:
                continue
            sql_txt = getattr(resp, "validated_sql", None) or getattr(resp, "sql", "") or ""
            err_txt = getattr(resp, "error", None)
            ex_ms = float(getattr(resp, "execution_time_ms", 0.0) or getattr(resp, "latency_ms", 0.0) or 0.0)
            clar_obj = getattr(resp, "clarification", None)
            clar_txt = getattr(clar_obj, "prompt", "") if clar_obj is not None else ""
            summary_txt = getattr(resp, "executive_summary", "") or clar_txt or ""
            ok = not bool(err_txt)
            if ok:
                successful += 1
            else:
                failed += 1
            if ex_ms > 0:
                exec_times.append(ex_ms)
            if sql_txt:
                tokens = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", sql_txt.lower())
                for tok in {t for t in tokens if t in lower_table_map}:
                    real_t = lower_table_map[tok]
                    table_counts[real_t] = table_counts.get(real_t, 0) + 1
            activity_rows.append({
                "Seq": idx,
                "Type": "Analyst Chat",
                "Prompt": q_text or "Natural Language Query",
                "Status": "Success" if ok else "Failed",
                "Latency (ms)": round(ex_ms, 1) if ex_ms > 0 else None,
                "Summary": summary_txt[:110],
            })
        for idx, arch in enumerate(sql_arch_hist, 1):
            successful += 1
            q_txt = str(arch.get("prompt", "") if isinstance(arch, dict) else getattr(arch, "question", ""))[:90]
            activity_rows.append({
                "Seq": len(activity_rows) + 1,
                "Type": "SQL Architect",
                "Prompt": q_txt or "Complex SQL Synthesis",
                "Status": "Success",
                "Latency (ms)": None,
                "Summary": "Complex SQL query synthesized",
            })
        total_queries = successful + failed

    insights_count = (
        successful
        + (1 if session_state.get("rca_result") else 0)
        + (1 if session_state.get("forecast_result") else 0)
        + (1 if session_state.get("current_report") else 0)
    )
    avg_ms = round(float(np.mean(exec_times)), 1) if exec_times else None

    return {
        "total_queries": total_queries,
        "successful": successful,
        "failed": failed,
        "avg_response_ms": avg_ms,
        "insights_generated": insights_count,
        "table_counts": table_counts,
        "activity_rows": activity_rows,
    }


def detect_column_roles(df: pd.DataFrame) -> Dict[str, Any]:
    """Identify numeric, categorical, date, and business-semantic columns from actual DataFrame."""
    if df is None or df.empty:
        return {
            "date_cols": [],
            "numeric_cols": [],
            "categorical_cols": [],
            "business": {},
        }

    date_cols: List[str] = []
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []

    for col in df.columns:
        s = df[col]
        cl = col.lower()
        if pd.api.types.is_datetime64_any_dtype(s):
            date_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            if not cl.endswith("_id") and cl != "id":
                numeric_cols.append(col)
        else:
            sample = s.dropna().astype(str).head(25)
            is_dt = False
            if not sample.empty and (
                any(k in cl for k in ("date", "time", "month", "created", "updated", "period", "year"))
                or sample.str.contains(r"\d{4}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}").mean() >= 0.5
            ):
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.6:
                    is_dt = True
            if is_dt:
                date_cols.append(col)
            else:
                nunique = s.nunique(dropna=True)
                if 1 < nunique <= max(60, int(len(df) * 0.45)):
                    categorical_cols.append(col)

    # Business semantic matching (strictly only if column exists)
    def _find_col(keywords: Tuple[str, ...], pool: List[str]) -> Optional[str]:
        for kw in keywords:
            for c in pool:
                if kw in c.lower():
                    return c
        return None

    all_cols = list(df.columns)
    business = {
        "revenue": _find_col(("revenue", "total_amount", "net_amount", "amount", "gmv", "turnover", "billing", "fee"), numeric_cols),
        "sales": _find_col(("sales", "quantity", "qty", "units", "orders", "volume"), numeric_cols),
        "profit": _find_col(("profit", "net_income", "ebitda", "margin_amount"), numeric_cols),
        "cost": _find_col(("cost", "expense", "cogs", "discount"), numeric_cols),
        "margin_pct": _find_col(("margin", "profit_pct", "roi"), numeric_cols),
        "customer": _find_col(("customer", "client", "patient", "student", "user", "account", "member"), all_cols),
        "product": _find_col(("product", "item", "sku", "service", "treatment", "course"), categorical_cols),
        "region": _find_col(("region", "country", "city", "state", "branch", "location", "zone"), categorical_cols),
        "category": _find_col(("category", "department", "segment", "type", "channel", "status"), categorical_cols),
    }

    return {
        "date_cols": date_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "business": business,
    }


def detect_numeric_outliers_iqr(df: pd.DataFrame, numeric_cols: List[str]) -> Tuple[int, pd.DataFrame]:
    """Count total IQR outliers across numeric columns and return summary table."""
    rows = []
    total_outliers = 0
    for col in numeric_cols[:12]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 8:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        out_cnt = int(((s < low) | (s > high)).sum())
        if out_cnt > 0:
            total_outliers += out_cnt
            rows.append({
                "Column": col,
                "Outlier Count": out_cnt,
                "Outlier %": round(out_cnt / len(s) * 100, 2),
                "Lower Fence": round(low, 2),
                "Upper Fence": round(high, 2),
            })
    return total_outliers, pd.DataFrame(rows)


def compute_smart_insights(
    df: pd.DataFrame,
    roles: Dict[str, Any],
    eda_rep: EDAReport,
    outliers_df: pd.DataFrame,
) -> List[Dict[str, str]]:
    """Generate real, grounded statistical insights with source columns & confidence."""
    insights: List[Dict[str, str]] = []
    num_cols = roles.get("numeric_cols", [])
    cat_cols = roles.get("categorical_cols", [])
    date_cols = roles.get("date_cols", [])

    # 1. Trend insight if date + numeric
    if date_cols and num_cols:
        dcol, ncol = date_cols[0], num_cols[0]
        tmp = df[[dcol, ncol]].copy()
        tmp["_dt"] = pd.to_datetime(tmp[dcol], errors="coerce", format="mixed")
        tmp["_v"] = pd.to_numeric(tmp[ncol], errors="coerce")
        tmp = tmp.dropna(subset=["_dt", "_v"]).sort_values("_dt")
        if len(tmp) >= 6:
            tmp["_m"] = tmp["_dt"].dt.to_period("M")
            grp = tmp.groupby("_m")["_v"].sum().sort_index()
            if len(grp) >= 2:
                prev_v, curr_v = float(grp.iloc[-2]), float(grp.iloc[-1])
                pct = ((curr_v - prev_v) / abs(prev_v) * 100.0) if prev_v != 0 else 0.0
                direction = "increased" if pct >= 0 else "decreased"
                insights.append({
                    "category": "Trend",
                    "title": f"`{ncol}` {direction} by {abs(pct):.1f}% in latest period ({grp.index[-1]})",
                    "explanation": f"Compared {grp.index[-2]} ({prev_v:,.2f}) vs {grp.index[-1]} ({curr_v:,.2f}).",
                    "columns": f"{dcol}, {ncol}",
                    "confidence": "High (Exact Period Aggregation)",
                })

    # 2. Top Correlation insight
    if len(num_cols) >= 2:
        corr = df[num_cols[:10]].apply(pd.to_numeric, errors="coerce").corr()
        best_pair = None
        best_r = 0.0
        cols_c = list(corr.columns)
        for i in range(len(cols_c)):
            for j in range(i + 1, len(cols_c)):
                r_val = corr.iloc[i, j]
                if pd.notna(r_val) and abs(r_val) > abs(best_r):
                    best_r = float(r_val)
                    best_pair = (cols_c[i], cols_c[j])
        if best_pair and abs(best_r) >= 0.35:
            rel = "positive" if best_r > 0 else "negative"
            strength = "Strong" if abs(best_r) >= 0.7 else "Moderate"
            insights.append({
                "category": "Correlation",
                "title": f"{strength} {rel} correlation (r = {best_r:+.2f}) between `{best_pair[0]}` and `{best_pair[1]}`",
                "explanation": f"Pearson correlation across {len(df):,} rows indicates `{best_pair[0]}` and `{best_pair[1]}` move {'together' if best_r > 0 else 'in opposite directions'}.",
                "columns": f"{best_pair[0]}, {best_pair[1]}",
                "confidence": f"{strength} (r={best_r:+.2f})",
            })

    # 3. Category dominance insight
    if cat_cols and num_cols:
        ccol, ncol = cat_cols[0], num_cols[0]
        grp_cat = df.groupby(ccol, dropna=False)[ncol].sum().sort_values(ascending=False)
        total_v = float(grp_cat.sum())
        if total_v > 0 and not grp_cat.empty:
            top_name = str(grp_cat.index[0])
            top_share = float(grp_cat.iloc[0]) / total_v * 100.0
            insights.append({
                "category": "Concentration",
                "title": f"`{top_name}` accounts for {top_share:.1f}% of total `{ncol}`",
                "explanation": f"Top segment in `{ccol}` contributes {float(grp_cat.iloc[0]):,.2f} out of {total_v:,.2f}.",
                "columns": f"{ccol}, {ncol}",
                "confidence": "High (Exact Share)",
            })

    # 4. Outlier / Quality anomaly insight
    if not outliers_df.empty:
        top_out = outliers_df.sort_values("Outlier Count", ascending=False).iloc[0]
        insights.append({
            "category": "Anomaly",
            "title": f"{int(top_out['Outlier Count']):,} statistical outliers detected in `{top_out['Column']}` ({top_out['Outlier %']}%)",
            "explanation": f"Values fall outside IQR fences [{top_out['Lower Fence']}, {top_out['Upper Fence']}].",
            "columns": str(top_out["Column"]),
            "confidence": "IQR 1.5x Rule",
        })

    if eda_rep.total_missing_cells > 0:
        insights.append({
            "category": "Data Quality",
            "title": f"{eda_rep.total_missing_cells:,} missing cells ({eda_rep.missing_cells_percentage}%) across `{eda_rep.table_name}`",
            "explanation": "Imputing or cleaning missing fields in Data Health & EDA will improve SQL & BI accuracy.",
            "columns": eda_rep.table_name,
            "confidence": "Exact Scan",
        })

    return insights
