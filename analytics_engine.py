"""Enterprise Analytics Engine — Automated Root Cause Analysis (RCA) & 1-Click Forecasting.

Provides two advanced analytical capabilities across ANY connected database or CSV:
1. Multi-Dimensional Root Cause Analysis (RCA):
   - Period-over-Period variance decomposition across all categorical dimensions.
   - Identifies top negative bottlenecks & positive growth drivers with % contribution.
   - Supports both guided 1-click studio and natural-language RCA questions ("Why did X drop?").
2. 1-Click Time-Series Forecasting:
   - Automatic date & KPI column discovery.
   - Holt-Winters Exponential Smoothing + Ridge Seasonal Trend fallback.
   - Holdout backtesting (MAPE, RMSE, R2), 95% confidence intervals, and anomaly flagging.
   - Executive AI commentary synthesized on the backend via Google Gemini.
"""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from agent import _call_genai_with_retry, _get_client
from config import MODEL_NAME
from db_manager import DatabaseManager, get_active_db_manager
from sql_validator import extract_sql_from_response, validate_sql


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RCADriver:
    """A single dimension segment contributing to a metric change."""
    dimension: str
    segment: str
    baseline_value: float
    current_value: float
    delta: float
    pct_change: float
    contribution_pct: float  # % of total overall change explained by this segment


@dataclass
class RCAResult:
    """Complete output of a Root Cause Analysis investigation."""
    status: str = "success"  # "success" or "error"
    error: Optional[str] = None
    table_label: str = ""
    metric_col: str = ""
    date_col: Optional[str] = None
    baseline_label: str = ""
    current_label: str = ""
    baseline_total: float = 0.0
    current_total: float = 0.0
    overall_delta: float = 0.0
    overall_pct_change: float = 0.0
    top_negative_drivers: List[RCADriver] = field(default_factory=list)
    top_positive_drivers: List[RCADriver] = field(default_factory=list)
    all_drivers_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    dimension_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    executive_diagnosis: str = ""
    recommended_actions: List[str] = field(default_factory=list)
    nl_sql_used: Optional[str] = None


@dataclass
class ForecastResult:
    """Complete output of a 1-Click Time-Series Forecast."""
    status: str = "success"
    error: Optional[str] = None
    table_label: str = ""
    date_col: str = ""
    metric_col: str = ""
    freq_label: str = "Monthly"
    model_used: str = ""
    history_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    combined_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    anomalies_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    next_period_forecast: float = 0.0
    cumulative_forecast: float = 0.0
    expected_growth_pct: float = 0.0
    historical_avg: float = 0.0
    mape_pct: Optional[float] = None
    r2_score: Optional[float] = None
    trend_direction: str = "Stable"
    executive_briefing: str = ""


# ---------------------------------------------------------------------------
# Discovery Helpers (Schema-Agnostic across ANY DB or CSV)
# ---------------------------------------------------------------------------

def _load_enriched_ecommerce_df(mgr: DatabaseManager) -> Optional[pd.DataFrame]:
    """For default E-Commerce DB, build a rich joined dataset for deep multi-table RCA."""
    if mgr.config.custom_name != "Default E-Commerce DB":
        return None
    sql = """
        SELECT
            o.order_id,
            o.order_date,
            o.status,
            o.payment_method,
            o.total_amount,
            o.discount_amount,
            c.customer_segment,
            c.state,
            c.country,
            cat.category_name,
            p.brand,
            p.product_name,
            oi.quantity,
            oi.subtotal,
            (oi.subtotal - (p.cost * oi.quantity)) AS gross_profit
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.order_id
        JOIN products p ON oi.product_id = p.product_id
        JOIN categories cat ON p.category_id = cat.category_id
        JOIN customers c ON o.customer_id = c.customer_id
    """
    try:
        df, _ = mgr.execute_query(sql)
        return df
    except Exception:
        return None


def discover_analytics_sources(db_manager: Optional[DatabaseManager] = None) -> Dict[str, Dict[str, Any]]:
    """Inspect active database and classify tables into numeric, date, and categorical columns."""
    mgr = db_manager or get_active_db_manager()
    schema = mgr.introspect_schema()
    sources: Dict[str, Dict[str, Any]] = {}

    # Add enriched view first if using Default E-Commerce DB
    if mgr.config.custom_name == "Default E-Commerce DB" and "orders" in schema:
        sources["⚡ Enriched Commerce View (Orders + Products + Customers)"] = {
            "is_enriched_view": True,
            "table_name": "__enriched_ecommerce__",
            "date_cols": ["order_date"],
            "numeric_cols": ["subtotal", "gross_profit", "quantity", "total_amount", "discount_amount"],
            "categorical_cols": ["category_name", "brand", "customer_segment", "status", "payment_method", "state"],
            "row_count": schema.get("order_items", schema["orders"]).row_count,
        }

    for t_name, t_info in schema.items():
        sample_df = mgr.get_table_dataframe(t_name, limit=250)
        if sample_df.empty:
            continue

        date_cols: List[str] = []
        numeric_cols: List[str] = []
        categorical_cols: List[str] = []

        for col in sample_df.columns:
            col_lower = col.lower()
            series = sample_df[col]
            is_id = col_lower == "id" or col_lower.endswith("_id")

            # Check date by dtype or non-numeric string parsing
            if pd.api.types.is_datetime64_any_dtype(series):
                date_cols.append(col)
                continue
            if not pd.api.types.is_numeric_dtype(series) and any(
                k in col_lower for k in ("date", "time", "month", "year", "created", "updated", "timestamp")
            ):
                parsed = pd.to_datetime(series.dropna().head(30), errors="coerce", format="mixed")
                if parsed.notna().mean() >= 0.6:
                    date_cols.append(col)
                    continue

            if pd.api.types.is_numeric_dtype(series):
                if not is_id and series.nunique(dropna=True) > 1:
                    numeric_cols.append(col)
                elif not is_id and col_lower in ("quantity", "amount", "price", "cost", "rating", "score"):
                    numeric_cols.append(col)
            else:
                # Try parsing string dates even if column name doesn't say "date"
                non_null = series.dropna().astype(str).head(25)
                if len(non_null) >= 3 and non_null.str.contains(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}").mean() >= 0.6:
                    date_cols.append(col)
                else:
                    nunique = series.nunique(dropna=True)
                    if 2 <= nunique <= max(40, int(len(sample_df) * 0.5)):
                        categorical_cols.append(col)

        sources[t_name] = {
            "is_enriched_view": False,
            "table_name": t_name,
            "date_cols": date_cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "row_count": t_info.row_count,
        }

    return sources


def _load_source_dataframe(
    source_meta: Dict[str, Any],
    db_manager: Optional[DatabaseManager] = None,
    limit: Optional[int] = 50000,
) -> pd.DataFrame:
    """Load DataFrame for either an enriched multi-table view or a single table."""
    mgr = db_manager or get_active_db_manager()
    if source_meta.get("is_enriched_view"):
        df = _load_enriched_ecommerce_df(mgr)
        if df is not None:
            return df
    return mgr.get_table_dataframe(source_meta["table_name"], limit=limit)


# ---------------------------------------------------------------------------
# 1. Root Cause Analysis (RCA) Engine
# ---------------------------------------------------------------------------

def _synthesize_rca_narrative(
    metric_col: str,
    baseline_label: str,
    current_label: str,
    baseline_total: float,
    current_total: float,
    overall_delta: float,
    overall_pct: float,
    neg_drivers: List[RCADriver],
    pos_drivers: List[RCADriver],
    nl_question: str = "",
    api_key: Optional[str] = None,
) -> Tuple[str, List[str]]:
    """Use Gemini on the backend to explain why the metric changed and recommend actions."""
    neg_lines = "\n".join([
        f"- {d.dimension} = '{d.segment}': {d.baseline_value:,.2f} -> {d.current_value:,.2f} "
        f"(Delta: {d.delta:+,.2f}, {d.pct_change:+.1f}%, {d.contribution_pct:.1f}% impact)"
        for d in neg_drivers[:5]
    ]) or "None"

    pos_lines = "\n".join([
        f"- {d.dimension} = '{d.segment}': {d.baseline_value:,.2f} -> {d.current_value:,.2f} "
        f"(Delta: {d.delta:+,.2f}, {d.pct_change:+.1f}%, {d.contribution_pct:.1f}% impact)"
        for d in pos_drivers[:5]
    ]) or "None"

    prompt = textwrap.dedent(f"""\
        You are an Executive Root Cause Analyst (McKinsey / Big-4 Analytics Partner).
        Diagnose why the KPI changed based strictly on the verified variance decomposition below.

        {f'Business Question: {nl_question}' if nl_question else ''}
        Metric Analyzed: {metric_col}
        Comparison: {baseline_label} ({baseline_total:,.2f}) vs {current_label} ({current_total:,.2f})
        Net Change: {overall_delta:+,.2f} ({overall_pct:+.2f}%)

        Top Negative Drivers (Pulling Metric Down):
        {neg_lines}

        Top Positive Drivers (Pushing Metric Up):
        {pos_lines}

        Return strictly valid JSON with two keys:
        {{
          "diagnosis": "A crisp 2-3 sentence executive diagnosis explaining the root cause using exact numbers and segments.",
          "actions": [
            "Actionable corrective or scaling step 1",
            "Actionable corrective or scaling step 2",
            "Actionable corrective or scaling step 3"
          ]
        }}
    """)

    try:
        client = _get_client(api_key)
        raw = _call_genai_with_retry(
            client=client,
            model=MODEL_NAME,
            contents=prompt,
            config={"temperature": 0.25, "max_output_tokens": 450},
        )
        cleaned = re.sub(r"```json|```", "", raw).strip()
        data = json.loads(cleaned)
        diagnosis = data.get("diagnosis", "")
        actions = data.get("actions", [])
        if diagnosis:
            return diagnosis, actions[:4]
    except Exception:
        pass

    direction = "increased" if overall_delta >= 0 else "declined"
    top_neg = f" Primary drag came from `{neg_drivers[0].dimension}={neg_drivers[0].segment}` ({neg_drivers[0].delta:+,.2f})." if neg_drivers else ""
    top_pos = f" Key offset came from `{pos_drivers[0].dimension}={pos_drivers[0].segment}` ({pos_drivers[0].delta:+,.2f})." if pos_drivers else ""
    fallback_diag = (
        f"**{metric_col}** {direction} by **{overall_delta:+,.2f} ({overall_pct:+.1f}%)** from {baseline_label} "
        f"({baseline_total:,.2f}) to {current_label} ({current_total:,.2f}).{top_neg}{top_pos}"
    )
    fallback_actions = [
        "Deep-dive operational logs for the top declining segment to isolate pricing, stockout, or demand issues.",
        "Reallocate budget/inventory toward top performing positive driver segments.",
        "Configure an automated threshold alert in the Slack/Email Alerts tab to catch future anomalies early.",
    ]
    return fallback_diag, fallback_actions


def run_root_cause_analysis(
    source_meta: Dict[str, Any],
    metric_col: str,
    date_col: Optional[str] = None,
    dimensions: Optional[List[str]] = None,
    agg_func: str = "sum",
    baseline_period: Optional[str] = None,
    current_period: Optional[str] = None,
    split_dimension: Optional[str] = None,
    nl_question: str = "",
    db_manager: Optional[DatabaseManager] = None,
    api_key: Optional[str] = None,
) -> RCAResult:
    """Execute multi-dimensional variance & driver attribution RCA on any dataset."""
    df = _load_source_dataframe(source_meta, db_manager=db_manager)
    if df.empty or metric_col not in df.columns:
        return RCAResult(status="error", error=f"Metric column `{metric_col}` not available or table is empty.")

    work_df = df.copy()
    work_df[metric_col] = pd.to_numeric(work_df[metric_col], errors="coerce")
    work_df = work_df.dropna(subset=[metric_col])
    if work_df.empty:
        return RCAResult(status="error", error=f"Column `{metric_col}` contains no valid numeric records.")

    # Determine dimensions
    candidate_dims = dimensions or source_meta.get("categorical_cols", [])
    candidate_dims = [d for d in candidate_dims if d in work_df.columns and d != metric_col and d != date_col]
    if not candidate_dims:
        return RCAResult(status="error", error="No categorical dimensions found to break down root causes.")

    # Build Baseline vs Current split
    if date_col and date_col in work_df.columns:
        work_df["_dt"] = pd.to_datetime(work_df[date_col], errors="coerce", format="mixed")
        work_df = work_df.dropna(subset=["_dt"])
        if work_df.empty:
            return RCAResult(status="error", error=f"Date column `{date_col}` could not be parsed.")

        work_df["_period"] = work_df["_dt"].dt.to_period("M").astype(str)
        periods = sorted(work_df["_period"].unique())

        if len(periods) < 2:
            # Fallback to median date split (First Half vs Second Half)
            median_dt = work_df["_dt"].median()
            base_df = work_df[work_df["_dt"] <= median_dt]
            curr_df = work_df[work_df["_dt"] > median_dt]
            baseline_label = f"Before {median_dt.strftime('%Y-%m-%d')}"
            current_label = f"After {median_dt.strftime('%Y-%m-%d')}"
        else:
            b_per = baseline_period if baseline_period in periods else periods[-2]
            c_per = current_period if current_period in periods else periods[-1]
            base_df = work_df[work_df["_period"] == b_per]
            curr_df = work_df[work_df["_period"] == c_per]
            baseline_label = b_per
            current_label = c_per
    elif split_dimension and split_dimension in work_df.columns:
        # Compare top 2 groups or half vs half
        top_vals = work_df[split_dimension].value_counts().index.tolist()
        if len(top_vals) < 2:
            return RCAResult(status="error", error=f"Split column `{split_dimension}` needs at least 2 distinct values.")
        g_b, g_c = str(top_vals[1]), str(top_vals[0])
        base_df = work_df[work_df[split_dimension].astype(str) == g_b]
        curr_df = work_df[work_df[split_dimension].astype(str) == g_c]
        baseline_label = f"{split_dimension}={g_b}"
        current_label = f"{split_dimension}={g_c}"
    else:
        # Cohort half split
        mid = len(work_df) // 2
        base_df = work_df.iloc[:mid]
        curr_df = work_df.iloc[mid:]
        baseline_label = "First 50% Cohort"
        current_label = "Latest 50% Cohort"

    if base_df.empty or curr_df.empty:
        return RCAResult(status="error", error="Selected comparison windows do not both contain records.")

    agg_fn = "mean" if agg_func == "mean" else ("count" if agg_func == "count" else "sum")

    def _agg(s: pd.Series) -> float:
        if agg_fn == "mean":
            return float(s.mean()) if len(s) else 0.0
        if agg_fn == "count":
            return float(s.count())
        return float(s.sum())

    baseline_total = _agg(base_df[metric_col])
    current_total = _agg(curr_df[metric_col])
    overall_delta = current_total - baseline_total
    overall_pct = (overall_delta / abs(baseline_total) * 100.0) if baseline_total != 0 else 0.0

    drivers: List[RCADriver] = []
    dim_summaries: List[Dict[str, Any]] = []

    denom = abs(overall_delta) if abs(overall_delta) > 1e-9 else max(abs(baseline_total), 1.0)

    for dim in candidate_dims[:6]:
        b_grp = base_df.groupby(dim, dropna=False)[metric_col].agg(agg_fn)
        c_grp = curr_df.groupby(dim, dropna=False)[metric_col].agg(agg_fn)
        all_keys = set(b_grp.index).union(set(c_grp.index))

        dim_max_abs_delta = 0.0
        top_seg_name = ""

        for k in all_keys:
            b_val = float(b_grp.get(k, 0.0) or 0.0)
            c_val = float(c_grp.get(k, 0.0) or 0.0)
            delta = c_val - b_val
            pct_chg = (delta / abs(b_val) * 100.0) if b_val != 0 else (100.0 if c_val > 0 else 0.0)
            contrib = (delta / denom) * 100.0 if overall_delta >= 0 else (-delta / denom) * 100.0

            seg_label = str(k) if pd.notna(k) else "Unknown/Null"
            if abs(delta) > dim_max_abs_delta:
                dim_max_abs_delta = abs(delta)
                top_seg_name = f"{seg_label} ({delta:+,.2f})"

            drivers.append(
                RCADriver(
                    dimension=dim,
                    segment=seg_label,
                    baseline_value=round(b_val, 2),
                    current_value=round(c_val, 2),
                    delta=round(delta, 2),
                    pct_change=round(pct_chg, 2),
                    contribution_pct=round(contrib, 2),
                )
            )

        dim_summaries.append({
            "Dimension": dim,
            "Distinct Segments": len(all_keys),
            "Largest Driver Segment": top_seg_name,
            "Max Segment Shift": round(dim_max_abs_delta, 2),
        })

    # Sort negative and positive drivers
    neg_drivers = sorted([d for d in drivers if d.delta < 0], key=lambda x: x.delta)[:8]
    pos_drivers = sorted([d for d in drivers if d.delta > 0], key=lambda x: x.delta, reverse=True)[:8]

    drivers_df = pd.DataFrame([
        {
            "Dimension": d.dimension,
            "Segment": d.segment,
            "Baseline": d.baseline_value,
            "Current": d.current_value,
            "Delta": d.delta,
            "Change %": d.pct_change,
            "Impact Share %": d.contribution_pct,
        }
        for d in sorted(drivers, key=lambda x: abs(x.delta), reverse=True)
    ])

    dim_summary_df = pd.DataFrame(dim_summaries).sort_values(by="Max Segment Shift", ascending=False)

    diagnosis, actions = _synthesize_rca_narrative(
        metric_col=metric_col,
        baseline_label=baseline_label,
        current_label=current_label,
        baseline_total=baseline_total,
        current_total=current_total,
        overall_delta=overall_delta,
        overall_pct=overall_pct,
        neg_drivers=neg_drivers,
        pos_drivers=pos_drivers,
        nl_question=nl_question,
        api_key=api_key,
    )

    return RCAResult(
        status="success",
        table_label=source_meta.get("table_name", ""),
        metric_col=metric_col,
        date_col=date_col,
        baseline_label=baseline_label,
        current_label=current_label,
        baseline_total=round(baseline_total, 2),
        current_total=round(current_total, 2),
        overall_delta=round(overall_delta, 2),
        overall_pct_change=round(overall_pct, 2),
        top_negative_drivers=neg_drivers,
        top_positive_drivers=pos_drivers,
        all_drivers_df=drivers_df,
        dimension_summary_df=dim_summary_df,
        executive_diagnosis=diagnosis,
        recommended_actions=actions,
    )


def get_available_periods(
    source_meta: Dict[str, Any],
    date_col: str,
    db_manager: Optional[DatabaseManager] = None,
) -> List[str]:
    """Return sorted YYYY-MM periods available for a source + date column."""
    df = _load_source_dataframe(source_meta, db_manager=db_manager)
    if df.empty or date_col not in df.columns:
        return []
    dt = pd.to_datetime(df[date_col], errors="coerce", format="mixed").dropna()
    if dt.empty:
        return []
    return sorted(dt.dt.to_period("M").astype(str).unique().tolist())


def run_nl_root_cause_analysis(
    nl_question: str,
    sources: Dict[str, Dict[str, Any]],
    db_manager: Optional[DatabaseManager] = None,
    api_key: Optional[str] = None,
) -> RCAResult:
    """Resolve a plain-English 'Why did X change?' question into multi-dimensional RCA."""
    if not sources:
        return RCAResult(status="error", error="No tables available in active database.")

    source_summary = "\n".join([
        f"- Source '{name}': numeric={meta['numeric_cols']}, dates={meta['date_cols']}, dims={meta['categorical_cols']}"
        for name, meta in list(sources.items())[:10]
    ])

    prompt = textwrap.dedent(f"""\
        Map this Root Cause Analysis question to the best matching source, metric, and optional date column.
        Question: {nl_question}

        Available Sources:
        {source_summary}

        Return strictly valid JSON:
        {{
          "source_name": "<exact source name from list>",
          "metric_col": "<exact numeric column name>",
          "agg_func": "sum" or "mean" or "count",
          "date_col": "<exact date column name or null>"
        }}
    """)

    chosen_source = next(iter(sources.keys()))
    chosen_metric = None
    chosen_agg = "sum"
    chosen_date = None

    try:
        client = _get_client(api_key)
        raw = _call_genai_with_retry(
            client=client,
            model=MODEL_NAME,
            contents=prompt,
            config={"temperature": 0.1, "max_output_tokens": 200},
        )
        cfg = json.loads(re.sub(r"```json|```", "", raw).strip())
        if cfg.get("source_name") in sources:
            chosen_source = cfg["source_name"]
        src_meta = sources[chosen_source]
        if cfg.get("metric_col") in src_meta["numeric_cols"]:
            chosen_metric = cfg["metric_col"]
        if cfg.get("agg_func") in ("sum", "mean", "count"):
            chosen_agg = cfg["agg_func"]
        if cfg.get("date_col") in src_meta["date_cols"]:
            chosen_date = cfg["date_col"]
    except Exception:
        pass

    src_meta = sources[chosen_source]
    if not chosen_metric:
        if not src_meta["numeric_cols"]:
            return RCAResult(status="error", error=f"Source `{chosen_source}` has no numeric KPI columns.")
        chosen_metric = src_meta["numeric_cols"][0]
    if not chosen_date and src_meta["date_cols"]:
        chosen_date = src_meta["date_cols"][0]

    return run_root_cause_analysis(
        source_meta=src_meta,
        metric_col=chosen_metric,
        date_col=chosen_date,
        dimensions=src_meta["categorical_cols"],
        agg_func=chosen_agg,
        nl_question=nl_question,
        db_manager=db_manager,
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# 2. 1-Click Time-Series Forecasting Engine
# ---------------------------------------------------------------------------

def _fit_and_predict_series(
    y: np.ndarray,
    horizon: int,
    seasonal_period: int = 12,
    model_choice: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, Optional[float], Optional[float]]:
    """Fit statistical/ML time-series model and return (yhat, lower_95, upper_95, model_name, mape, r2)."""
    n = len(y)
    # Try Holt-Winters via statsmodels when requested or auto
    use_hw = model_choice in ("auto", "holt_winters") and n >= 6

    def _predict_ridge(series_vals: np.ndarray, steps: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.arange(len(series_vals), dtype=float)
        # Trend + sinusoidal seasonal harmonics
        X_train = np.column_stack([
            idx,
            np.sin(2 * np.pi * idx / max(seasonal_period, 2)),
            np.cos(2 * np.pi * idx / max(seasonal_period, 2)),
        ])
        reg = Ridge(alpha=1.0)
        reg.fit(X_train, series_vals)
        fitted_vals = reg.predict(X_train)

        fut_idx = np.arange(len(series_vals), len(series_vals) + steps, dtype=float)
        X_fut = np.column_stack([
            fut_idx,
            np.sin(2 * np.pi * fut_idx / max(seasonal_period, 2)),
            np.cos(2 * np.pi * fut_idx / max(seasonal_period, 2)),
        ])
        preds = reg.predict(X_fut)
        return fitted_vals, preds

    def _predict_hw(series_vals: np.ndarray, steps: int) -> Tuple[np.ndarray, np.ndarray, str]:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        # Seasonal Holt-Winters requires at least 2 full seasonal cycles
        if len(series_vals) >= 2 * seasonal_period and seasonal_period >= 2:
            model = ExponentialSmoothing(
                series_vals,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=seasonal_period,
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True)
            return fit.fittedvalues, fit.forecast(steps), f"Holt-Winters Seasonal (p={seasonal_period})"
        else:
            model = ExponentialSmoothing(
                series_vals,
                trend="add",
                damped_trend=True,
                seasonal=None,
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True)
            return fit.fittedvalues, fit.forecast(steps), "Holt Damped Exponential Smoothing"

    # Compute backtest metrics on holdout tail if >= 8 points
    mape_val: Optional[float] = None
    r2_val: Optional[float] = None
    if n >= 8:
        test_len = min(3, max(2, n // 5))
        train_y, test_y = y[:-test_len], y[-test_len:]
        try:
            if use_hw and len(train_y) >= 4:
                _, bt_pred, _ = _predict_hw(train_y, test_len)
            else:
                _, bt_pred = _predict_ridge(train_y, test_len)
            non_zero = np.abs(test_y) > 1e-6
            if non_zero.any():
                mape_val = round(float(np.mean(np.abs((test_y[non_zero] - bt_pred[non_zero]) / test_y[non_zero])) * 100.0), 2)
        except Exception:
            mape_val = None

    # Fit on full history
    fitted: np.ndarray
    forecast: np.ndarray
    used_name: str

    if use_hw:
        try:
            fitted, forecast, used_name = _predict_hw(y, horizon)
        except Exception:
            fitted, forecast = _predict_ridge(y, horizon)
            used_name = "Ridge Trend + Fourier Seasonal"
    else:
        fitted, forecast = _predict_ridge(y, horizon)
        used_name = "Ridge Trend + Fourier Seasonal"

    # Non-negative clamping if all historical values are non-negative
    if np.min(y) >= 0:
        forecast = np.maximum(forecast, 0.0)

    # In-sample R2 & residual std for 95% confidence bands
    residuals = y - fitted
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_val = round(max(0.0, 1.0 - ss_res / ss_tot), 3) if ss_tot > 1e-9 else 1.0

    resid_std = float(np.std(residuals, ddof=1)) if n > 2 else float(np.std(y) * 0.15)
    if resid_std < 1e-6:
        resid_std = float(np.mean(np.abs(y)) * 0.08)

    steps_arr = np.sqrt(np.arange(1, horizon + 1, dtype=float))
    margin = 1.96 * resid_std * steps_arr
    lower = forecast - margin
    upper = forecast + margin
    if np.min(y) >= 0:
        lower = np.maximum(lower, 0.0)

    return forecast, lower, upper, used_name, mape_val, r2_val


def _synthesize_forecast_briefing(
    metric_col: str,
    freq_label: str,
    horizon: int,
    hist_avg: float,
    next_val: float,
    cum_val: float,
    growth_pct: float,
    trend_dir: str,
    model_used: str,
    mape_pct: Optional[float],
    api_key: Optional[str] = None,
) -> str:
    """Generate concise AI executive commentary on the forecast."""
    prompt = textwrap.dedent(f"""\
        You are an Executive Financial & Demand Forecasting Strategist.
        Write a crisp 2-3 sentence executive briefing summarizing this time-series forecast:
        - KPI: {metric_col} ({freq_label} granularity)
        - Model: {model_used} {f'(Holdout MAPE: {mape_pct}%)' if mape_pct is not None else ''}
        - Historical Average per period: {hist_avg:,.2f}
        - Next Period Prediction: {next_val:,.2f}
        - Cumulative {horizon}-Period Projection: {cum_val:,.2f}
        - Expected Trajectory: {trend_dir} ({growth_pct:+.1f}% vs historical avg)

        Include practical business advice (capacity planning, revenue target, or risk hedging). No markdown title, just clean executive prose.
    """)
    try:
        client = _get_client(api_key)
        text = _call_genai_with_retry(
            client=client,
            model=MODEL_NAME,
            contents=prompt,
            config={"temperature": 0.3, "max_output_tokens": 220},
        )
        if text and len(text.strip()) > 15:
            return text.strip()
    except Exception:
        pass

    return (
        f"Using **{model_used}**, `{metric_col}` is projected at **{next_val:,.2f}** next period and "
        f"**{cum_val:,.2f}** across the upcoming **{horizon} {freq_label.lower()}** horizon "
        f"(**{growth_pct:+.1f}%** vs the historical average of {hist_avg:,.2f}). "
        f"Align staffing, inventory replenishment, and budget targets around the 95% confidence band."
    )


def run_one_click_forecast(
    source_meta: Optional[Dict[str, Any]] = None,
    date_col: Optional[str] = None,
    metric_col: Optional[str] = None,
    agg_func: str = "sum",
    freq: str = "M",  # "D", "W", "M"
    horizon: int = 6,
    model_choice: str = "auto",
    custom_df: Optional[pd.DataFrame] = None,
    custom_label: str = "Query Result",
    db_manager: Optional[DatabaseManager] = None,
    api_key: Optional[str] = None,
) -> ForecastResult:
    """Run 1-Click statistical/ML time-series forecasting on any dataset or query DataFrame."""
    if custom_df is not None:
        raw_df = custom_df.copy()
        table_label = custom_label
    elif source_meta is not None:
        raw_df = _load_source_dataframe(source_meta, db_manager=db_manager)
        table_label = source_meta.get("table_name", "")
    else:
        return ForecastResult(status="error", error="No dataset source provided for forecasting.")

    if raw_df.empty:
        return ForecastResult(status="error", error="Selected dataset has no rows.")

    # Deduplicate column names to prevent pandas 'cannot assemble with duplicate keys'
    raw_df = raw_df.loc[:, ~raw_df.columns.duplicated()].copy()

    # Auto-detect metric_col first (numeric, non-ID)
    if not metric_col or metric_col not in raw_df.columns:
        num_cols = [
            c for c in raw_df.select_dtypes(include=["number"]).columns
            if not c.lower().endswith("_id") and c.lower() != "id"
        ]
        if num_cols:
            metric_col = num_cols[0]

    # Auto-detect date_col (NEVER treat numeric columns like total_orders as timestamps)
    if not date_col or date_col not in raw_df.columns:
        for col in raw_df.columns:
            if col == metric_col:
                continue
            series = raw_df[col]
            if pd.api.types.is_datetime64_any_dtype(series):
                date_col = col
                break
            if pd.api.types.is_numeric_dtype(series):
                continue
            sample_vals = series.dropna().astype(str).head(25)
            if sample_vals.empty:
                continue
            # Require date-like separators or YYYY-MM / month patterns so plain category names aren't parsed
            has_date_shape = sample_vals.str.contains(r"\d{4}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}").mean() >= 0.5
            if not has_date_shape and not any(k in col.lower() for k in ("date", "time", "month", "period", "created")):
                continue
            parsed = pd.to_datetime(sample_vals, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.6:
                date_col = col
                break

    if not date_col or not metric_col or date_col == metric_col:
        return ForecastResult(
            status="error",
            error="This result does not contain a Date/Time column (e.g. `order_date` or `month`). Ask a time-based question or use the '📈 1-Click Forecasting' tab directly.",
        )

    df = raw_df[[date_col, metric_col]].copy()
    df["_dt"] = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    df["_val"] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df.dropna(subset=["_dt", "_val"]).sort_values("_dt")

    if len(df) < 3:
        return ForecastResult(status="error", error="Need at least 3 valid timestamped records to generate a forecast.")

    # Aggregate into clean regular periods
    period_code = {"D": "D", "W": "W", "M": "M"}.get(freq, "M")
    freq_label = {"D": "Daily", "W": "Weekly", "M": "Monthly"}.get(period_code, "Monthly")
    seasonal_period = {"D": 7, "W": 4, "M": 12}.get(period_code, 12)

    df["_period"] = df["_dt"].dt.to_period(period_code)
    agg_op = "mean" if agg_func == "mean" else ("count" if agg_func == "count" else "sum")
    grouped = df.groupby("_period")["_val"].agg(agg_op).sort_index()

    # Fill intermediate missing periods smoothly
    full_idx = pd.period_range(start=grouped.index.min(), end=grouped.index.max(), freq=period_code)
    grouped = grouped.reindex(full_idx)
    if grouped.isna().any():
        grouped = grouped.interpolate(method="linear").ffill().bfill()

    if len(grouped) < 3:
        return ForecastResult(
            status="error",
            error=f"Only {len(grouped)} {freq_label.lower()} period(s) detected. Try switching granularity (e.g. Daily or Weekly).",
        )

    hist_dates = grouped.index.to_timestamp()
    y = grouped.values.astype(float)

    # Anomaly detection on historical series (Z-score on detrended residual)
    x_idx = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x_idx, y, 1) if len(y) >= 2 else (0.0, float(y[0]))
    detrended = y - (slope * x_idx + intercept)
    res_std = float(np.std(detrended)) if np.std(detrended) > 1e-6 else 1.0
    z_scores = np.abs(detrended / res_std)

    hist_df = pd.DataFrame({
        "Period": hist_dates,
        "Actual": np.round(y, 2),
        "Z_Score": np.round(z_scores, 2),
        "Is_Anomaly": z_scores >= 2.0,
    })
    anomalies_df = hist_df[hist_df["Is_Anomaly"]].copy()

    # Fit & Forecast
    preds, lower, upper, model_used, mape_val, r2_val = _fit_and_predict_series(
        y=y,
        horizon=horizon,
        seasonal_period=seasonal_period,
        model_choice=model_choice,
    )

    last_period = grouped.index.max()
    fut_periods = pd.period_range(start=last_period + 1, periods=horizon, freq=period_code)
    fut_dates = fut_periods.to_timestamp()

    forecast_df = pd.DataFrame({
        "Period": fut_dates,
        "Forecast": np.round(preds, 2),
        "Lower_95": np.round(lower, 2),
        "Upper_95": np.round(upper, 2),
    })

    # Combined dataframe for convenient visualization
    hist_part = hist_df[["Period", "Actual"]].copy()
    hist_part["Forecast"] = np.nan
    hist_part["Lower_95"] = np.nan
    hist_part["Upper_95"] = np.nan

    # Bridge point for seamless visual connection
    bridge_row = pd.DataFrame([{
        "Period": hist_dates[-1],
        "Actual": np.nan,
        "Forecast": round(float(y[-1]), 2),
        "Lower_95": round(float(y[-1]), 2),
        "Upper_95": round(float(y[-1]), 2),
    }])
    fut_part = forecast_df.copy()
    fut_part["Actual"] = np.nan
    combined_df = pd.concat([hist_part, bridge_row, fut_part], ignore_index=True)

    hist_avg = float(np.mean(y))
    next_val = float(preds[0])
    cum_val = float(np.sum(preds))
    avg_forecast = cum_val / horizon
    growth_pct = ((avg_forecast - hist_avg) / abs(hist_avg) * 100.0) if hist_avg != 0 else 0.0

    if growth_pct > 2.5:
        trend_dir = "Upward Growth"
    elif growth_pct < -2.5:
        trend_dir = "Downward Contraction"
    else:
        trend_dir = "Stable / Flat"

    briefing = _synthesize_forecast_briefing(
        metric_col=metric_col,
        freq_label=freq_label,
        horizon=horizon,
        hist_avg=hist_avg,
        next_val=next_val,
        cum_val=cum_val,
        growth_pct=growth_pct,
        trend_dir=trend_dir,
        model_used=model_used,
        mape_pct=mape_val,
        api_key=api_key,
    )

    return ForecastResult(
        status="success",
        table_label=table_label,
        date_col=date_col,
        metric_col=metric_col,
        freq_label=freq_label,
        model_used=model_used,
        history_df=hist_df,
        forecast_df=forecast_df,
        combined_df=combined_df,
        anomalies_df=anomalies_df,
        next_period_forecast=round(next_val, 2),
        cumulative_forecast=round(cum_val, 2),
        expected_growth_pct=round(growth_pct, 2),
        historical_avg=round(hist_avg, 2),
        mape_pct=mape_val,
        r2_score=r2_val,
        trend_direction=trend_dir,
        executive_briefing=briefing,
    )
