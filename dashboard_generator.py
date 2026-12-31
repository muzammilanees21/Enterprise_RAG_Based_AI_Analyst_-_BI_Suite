"""Executive Dashboard Generator — Automated Multi-Chart Business Intelligence Layouts.

Generates complete, executive-grade corporate dashboards:
1. Executive Revenue & Financial Dashboard
2. Operations, Order Status & Logistics Dashboard
3. Customer Cohorts & Segment Performance Dashboard
4. Dynamic AI Auto-Dashboard (adapts automatically to ANY newly connected database)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from config import MODEL_NAME
from db_manager import get_active_currency_info, get_active_db_manager
from sql_validator import extract_sql_from_response, validate_sql


@dataclass
class DashboardWidget:
    """An individual visualization card on the executive dashboard."""
    title: str
    chart_type: str  # "kpi_cards", "bar", "line", "area", "pie", "table"
    sql: str
    df: pd.DataFrame
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    description: str = ""
    kpis: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class ExecutiveDashboard:
    """A full multi-widget corporate dashboard."""
    title: str
    subtitle: str
    widgets: List[DashboardWidget] = field(default_factory=list)
    status: str = "success"
    error: Optional[str] = None


PRESET_DASHBOARDS = {
    "revenue_pnl": {
        "title": "Corporate Revenue & Profitability Dashboard",
        "subtitle": "Macro revenue generation, monthly run-rate, brand profitability margins, and product performance.",
        "specs": [
            {
                "title": "Executive KPI Scorecard",
                "chart_type": "kpi_cards",
                "sql": """
                    SELECT 
                        ROUND(SUM(total_amount), 2) AS total_net_revenue,
                        COUNT(DISTINCT order_id) AS total_orders,
                        ROUND(AVG(total_amount), 2) AS avg_order_value,
                        ROUND(SUM(discount_amount), 2) AS total_discounts
                    FROM orders
                    WHERE status NOT IN ('Cancelled', 'Returned');
                """,
                "description": "High-level fiscal benchmarks across non-cancelled/returned orders.",
            },
            {
                "title": "Monthly Revenue Trend (2024–2026)",
                "chart_type": "line",
                "sql": """
                    SELECT strftime('%Y-%m', order_date) AS month,
                           ROUND(SUM(total_amount), 2) AS revenue
                    FROM orders
                    WHERE status NOT IN ('Cancelled', 'Returned')
                    GROUP BY month
                    ORDER BY month;
                """,
                "x_col": "month",
                "y_col": "revenue",
                "description": "Trajectory of net monthly revenue over time.",
            },
            {
                "title": "Profit Margin by Brand (%)",
                "chart_type": "bar",
                "sql": """
                    SELECT p.brand,
                           ROUND(100.0 * (SUM(oi.subtotal) - SUM(p.cost * oi.quantity)) / SUM(oi.subtotal), 2) AS margin_pct
                    FROM order_items oi
                    JOIN products p ON oi.product_id = p.product_id
                    JOIN orders o ON oi.order_id = o.order_id
                    WHERE o.status NOT IN ('Cancelled', 'Returned')
                    GROUP BY p.brand
                    ORDER BY margin_pct DESC
                    LIMIT 10;
                """,
                "x_col": "brand",
                "y_col": "margin_pct",
                "description": "Top brands ranked by gross profit margin percentage.",
            },
            {
                "title": "Revenue Distribution by Payment Channel",
                "chart_type": "pie",
                "sql": """
                    SELECT payment_method,
                           ROUND(SUM(total_amount), 2) AS total_revenue
                    FROM orders
                    WHERE status NOT IN ('Cancelled', 'Returned')
                    GROUP BY payment_method
                    ORDER BY total_revenue DESC;
                """,
                "x_col": "payment_method",
                "y_col": "total_revenue",
                "description": "Share of net revenue processed by payment gateway.",
            },
            {
                "title": "Top Product Categories by Revenue ($)",
                "chart_type": "bar",
                "sql": """
                    SELECT c.category_name,
                           ROUND(SUM(oi.subtotal), 2) AS category_revenue
                    FROM order_items oi
                    JOIN products p ON oi.product_id = p.product_id
                    JOIN categories c ON p.category_id = c.category_id
                    JOIN orders o ON oi.order_id = o.order_id
                    WHERE o.status NOT IN ('Cancelled', 'Returned')
                    GROUP BY c.category_id, c.category_name
                    ORDER BY category_revenue DESC
                    LIMIT 8;
                """,
                "x_col": "category_name",
                "y_col": "category_revenue",
                "description": "Highest-grossing product categories across active orders.",
            },
            {
                "title": "Net Revenue by Top States ($)",
                "chart_type": "bar",
                "sql": """
                    SELECT c.state,
                           ROUND(SUM(o.total_amount), 2) AS state_revenue
                    FROM orders o
                    JOIN customers c ON o.customer_id = c.customer_id
                    WHERE o.status NOT IN ('Cancelled', 'Returned')
                    GROUP BY c.state
                    ORDER BY state_revenue DESC
                    LIMIT 8;
                """,
                "x_col": "state",
                "y_col": "state_revenue",
                "description": "Regional revenue concentration across top-performing states.",
            },
        ],
    },
    "operations_logistics": {
        "title": "Operations, Fulfillment & Logistics Dashboard",
        "subtitle": "Order lifecycle queue, fulfillment velocity, category return rates, and pipeline health.",
        "specs": [
            {
                "title": "Operations Pipeline KPIs",
                "chart_type": "kpi_cards",
                "sql": """
                    SELECT 
                        COUNT(CASE WHEN status IN ('Pending', 'Processing') THEN 1 END) AS pending_queue,
                        COUNT(CASE WHEN status = 'Delivered' THEN 1 END) AS fulfilled_orders,
                        COUNT(CASE WHEN status = 'Returned' THEN 1 END) AS returned_orders,
                        CAST(ROUND(AVG(CASE WHEN status = 'Delivered' AND delivery_date IS NOT NULL THEN (julianday(delivery_date) - julianday(order_date)) END), 0) AS INTEGER) AS avg_delivery_days
                    FROM orders;
                """,
                "description": "Real-time order pipeline and delivery metrics.",
            },
            {
                "title": "Monthly Delivered Order Volume",
                "chart_type": "area",
                "sql": """
                    SELECT strftime('%Y-%m', order_date) AS month,
                           COUNT(*) AS delivered_orders
                    FROM orders
                    WHERE status = 'Delivered'
                    GROUP BY month
                    ORDER BY month;
                """,
                "x_col": "month",
                "y_col": "delivered_orders",
                "description": "Monthly fulfillment throughput for successfully delivered orders.",
            },
            {
                "title": "Order Status Distribution",
                "chart_type": "pie",
                "sql": """
                    SELECT status, COUNT(*) AS order_count
                    FROM orders
                    GROUP BY status
                    ORDER BY order_count DESC;
                """,
                "x_col": "status",
                "y_col": "order_count",
                "description": "Volume breakdown by fulfillment status.",
            },
            {
                "title": "Return Rate by Product Category (%)",
                "chart_type": "bar",
                "sql": """
                    SELECT c.category_name,
                           ROUND(100.0 * COUNT(CASE WHEN o.status = 'Returned' THEN 1 END) / COUNT(*), 1) AS return_rate_pct
                    FROM orders o
                    JOIN order_items oi ON o.order_id = oi.order_id
                    JOIN products p ON oi.product_id = p.product_id
                    JOIN categories c ON p.category_id = c.category_id
                    GROUP BY c.category_id, c.category_name
                    HAVING COUNT(*) >= 20
                    ORDER BY return_rate_pct DESC
                    LIMIT 8;
                """,
                "x_col": "category_name",
                "y_col": "return_rate_pct",
                "description": "Categories exhibiting the highest customer return rates.",
            },
            {
                "title": "Order Volume by Day of Week",
                "chart_type": "bar",
                "sql": """
                    SELECT CASE CAST(strftime('%w', order_date) AS INTEGER)
                             WHEN 0 THEN 'Sun' WHEN 1 THEN 'Mon'
                             WHEN 2 THEN 'Tue' WHEN 3 THEN 'Wed'
                             WHEN 4 THEN 'Thu' WHEN 5 THEN 'Fri'
                             WHEN 6 THEN 'Sat'
                           END AS day_of_week,
                           COUNT(*) AS order_count
                    FROM orders
                    GROUP BY strftime('%w', order_date)
                    ORDER BY strftime('%w', order_date);
                """,
                "x_col": "day_of_week",
                "y_col": "order_count",
                "description": "Fulfillment intake volume across days of the week.",
            },
            {
                "title": "Avg Delivery Days by Top States",
                "chart_type": "bar",
                "sql": """
                    SELECT c.state,
                           CAST(ROUND(AVG(julianday(o.delivery_date) - julianday(o.order_date)), 0) AS INTEGER) AS avg_delivery_days
                    FROM orders o
                    JOIN customers c ON o.customer_id = c.customer_id
                    WHERE o.status = 'Delivered' AND o.delivery_date IS NOT NULL
                    GROUP BY c.state
                    HAVING COUNT(*) >= 10
                    ORDER BY avg_delivery_days DESC
                    LIMIT 8;
                """,
                "x_col": "state",
                "y_col": "avg_delivery_days",
                "description": "Whole-day average shipping lead time across states.",
            },
        ],
    },
    "customer_cohorts": {
        "title": "Customer Segmentation & Growth Dashboard",
        "subtitle": "Segment value, customer acquisition velocity, and geographical concentration.",
        "specs": [
            {
                "title": "Customer Base KPIs",
                "chart_type": "kpi_cards",
                "sql": """
                    SELECT 
                        COUNT(*) AS total_customers,
                        COUNT(CASE WHEN customer_segment = 'VIP' THEN 1 END) AS vip_customers,
                        COUNT(CASE WHEN customer_segment = 'Premium' THEN 1 END) AS premium_customers,
                        CAST(ROUND(AVG(julianday('now') - julianday(signup_date)), 0) AS INTEGER) AS avg_tenure_days
                    FROM customers;
                """,
                "description": "Customer demographics and membership tier distributions.",
            },
            {
                "title": "Monthly Customer Signups",
                "chart_type": "area",
                "sql": """
                    SELECT strftime('%Y-%m', signup_date) AS month,
                           COUNT(*) AS new_signups
                    FROM customers
                    GROUP BY month
                    ORDER BY month;
                """,
                "x_col": "month",
                "y_col": "new_signups",
                "description": "Acquisition pace over monthly cohorts.",
            },
            {
                "title": "Average Order Value by Segment ($)",
                "chart_type": "bar",
                "sql": """
                    SELECT c.customer_segment,
                           ROUND(AVG(o.total_amount), 2) AS avg_order_value
                    FROM orders o
                    JOIN customers c ON o.customer_id = c.customer_id
                    WHERE o.status NOT IN ('Cancelled', 'Returned')
                    GROUP BY c.customer_segment
                    ORDER BY avg_order_value DESC;
                """,
                "x_col": "customer_segment",
                "y_col": "avg_order_value",
                "description": "Purchasing power across customer tiers.",
            },
            {
                "title": "Revenue Share by Customer Segment",
                "chart_type": "pie",
                "sql": """
                    SELECT c.customer_segment,
                           ROUND(SUM(o.total_amount), 2) AS total_revenue
                    FROM orders o
                    JOIN customers c ON o.customer_id = c.customer_id
                    WHERE o.status NOT IN ('Cancelled', 'Returned')
                    GROUP BY c.customer_segment
                    ORDER BY total_revenue DESC;
                """,
                "x_col": "customer_segment",
                "y_col": "total_revenue",
                "description": "Proportion of total revenue contributed by VIP, Premium, and Regular cohorts.",
            },
            {
                "title": "Top 8 Customer Cities",
                "chart_type": "bar",
                "sql": """
                    SELECT city, COUNT(*) AS customer_count
                    FROM customers
                    GROUP BY city
                    ORDER BY customer_count DESC
                    LIMIT 8;
                """,
                "x_col": "city",
                "y_col": "customer_count",
                "description": "Geographical distribution of active accounts.",
            },
            {
                "title": "Customer Review Rating Breakdown",
                "chart_type": "bar",
                "sql": """
                    SELECT (CAST(rating AS TEXT) || ' Stars') AS star_rating,
                           COUNT(*) AS review_count
                    FROM reviews
                    GROUP BY rating
                    ORDER BY rating DESC;
                """,
                "x_col": "star_rating",
                "y_col": "review_count",
                "description": "Distribution of customer satisfaction scores (1 to 5 stars).",
            },
        ],
    },
}


def _format_kpi_value(col_name: str, val_data: Any, currency_symbol: Optional[str] = None) -> str:
    """Format numeric KPI values cleanly with currency/percentage/integer rules.

    Discrete metrics (days, tenure, age, counts, orders, units, stock) NEVER show decimal points.
    """
    import numbers
    if val_data is None or (isinstance(val_data, float) and pd.isna(val_data)):
        return "0"
    cl = col_name.lower()
    if "pct" in cl or "rate" in cl or "margin" in cl or "percent" in cl:
        return f"{float(val_data):.1f}%"
    is_discrete_int = any(k in cl for k in (
        "count", "orders", "customers", "units", "items", "quantity", "qty",
        "records", "users", "days", "day", "tenure", "age", "years",
        "months", "weeks", "hours", "stock", "rank", "queue",
    ))
    is_money = any(k in cl for k in (
        "revenue", "amount", "value", "discount", "profit", "spend",
        "price", "cost", "avg_order", "bill", "salary",
    ))
    if (not is_discrete_int or any(k in cl for k in ("revenue", "amount", "spend", "profit", "cost", "price", "bill", "salary", "order_value"))) and is_money:
        sym = currency_symbol if currency_symbol is not None else get_active_currency_info()["symbol"]
        return f"{sym}{float(val_data):,.2f}"
    if isinstance(val_data, numbers.Real) and not isinstance(val_data, bool):
        num = float(val_data)
        if is_discrete_int or num.is_integer():
            return f"{int(round(num)):,}"
        return f"{num:,.1f}"
    return str(val_data)


def get_ecommerce_slicer_options() -> Dict[str, List[str]]:
    """Fetch live slicer dropdown values for Default E-Commerce DB."""
    mgr = get_active_db_manager()
    categories = ["All Categories"]
    payments = ["All Methods"]
    try:
        df_c, _ = mgr.execute_query("SELECT DISTINCT category_name FROM categories ORDER BY category_name LIMIT 30")
        if not df_c.empty:
            categories += [str(x) for x in df_c["category_name"].dropna().tolist()]
        df_p, _ = mgr.execute_query("SELECT DISTINCT payment_method FROM orders ORDER BY payment_method LIMIT 15")
        if not df_p.empty:
            payments += [str(x) for x in df_p["payment_method"].dropna().tolist()]
    except Exception:
        pass
    return {"categories": categories, "payments": payments}


def get_dynamic_slicer_options(db_manager=None) -> Dict[str, Any]:
    """Inspect ANY connected CSV/DB and discover dataset-specific categorical & date slicers.

    Returns:
      {
        "categorical": [{"table": ..., "column": ..., "options": ["All", ...]}],
        "date_slicer": {"table": ..., "column": ...} or None,
      }
    """
    mgr = db_manager or get_active_db_manager()
    schema = mgr.introspect_schema()
    if not schema:
        return {"categorical": [], "date_slicer": None}

    tables_sorted = sorted(schema.values(), key=lambda t: t.row_count, reverse=True)
    categorical_slicers: List[Dict[str, Any]] = []
    date_slicer: Optional[Dict[str, str]] = None
    seen_cols = set()

    for tbl in tables_sorted[:4]:
        df_sample = mgr.get_table_dataframe(tbl.name, limit=1000)
        if df_sample.empty:
            continue

        for col in df_sample.columns:
            cl = col.lower()
            series = df_sample[col]

            # Detect primary date column for timeframe slicer
            if date_slicer is None and not pd.api.types.is_numeric_dtype(series):
                if pd.api.types.is_datetime64_any_dtype(series) or any(k in cl for k in ("date", "time", "month", "created", "admission", "hire", "order")):
                    parsed = pd.to_datetime(series.dropna().head(30), errors="coerce", format="mixed")
                    if parsed.notna().mean() >= 0.6:
                        date_slicer = {"table": tbl.name, "column": col}
                        continue

            if cl in seen_cols or cl == "id" or cl.endswith("_id"):
                continue
            if any(k in cl for k in ("date", "time", "email", "phone", "address", "text", "url", "description", "notes")):
                continue

            if not pd.api.types.is_numeric_dtype(series):
                vc = series.dropna().astype(str).str.strip()
                vc = vc[vc != ""]
                nunique = vc.nunique()
                if 2 <= nunique <= 60:
                    top_vals = vc.value_counts().head(25).index.tolist()
                    categorical_slicers.append({
                        "table": tbl.name,
                        "column": col,
                        "options": ["All"] + sorted(top_vals),
                    })
                    seen_cols.add(cl)
            if len(categorical_slicers) >= 3:
                break
        if len(categorical_slicers) >= 3 and date_slicer is not None:
            break

    return {"categorical": categorical_slicers, "date_slicer": date_slicer}


def _compute_ecommerce_kpi_deltas(
    mgr,
    preset_id: str,
    timeframe: str = "All Time",
    segment: str = "All Segments",
    category: str = "All Categories",
    order_status: str = "Default Active",
    payment_method: str = "All Methods",
) -> Dict[str, Dict[str, Any]]:
    """Compute real MoM deltas and mini sparklines for default E-Commerce KPIs respecting all slicers."""
    deltas: Dict[str, Dict[str, Any]] = {}

    try:
        base_q = """
            SELECT strftime('%Y-%m', o.order_date) AS m,
                   ROUND(SUM(o.total_amount), 2) AS total_net_revenue,
                   COUNT(DISTINCT o.order_id) AS total_orders,
                   ROUND(AVG(o.total_amount), 2) AS avg_order_value,
                   ROUND(SUM(o.discount_amount), 2) AS total_discounts,
                   COUNT(CASE WHEN o.status IN ('Pending', 'Processing') THEN 1 END) AS pending_queue,
                   COUNT(CASE WHEN o.status = 'Delivered' THEN 1 END) AS fulfilled_orders,
                   COUNT(CASE WHEN o.status = 'Returned' THEN 1 END) AS returned_orders
            FROM orders o
            WHERE o.order_date IS NOT NULL AND o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY m
            ORDER BY m;
        """
        # For operations_logistics we want all statuses unless filtered
        if preset_id == "operations_logistics":
            base_q = base_q.replace("AND o.status NOT IN ('Cancelled', 'Returned')", "")

        sliced_q = _apply_ecommerce_slicers(
            base_q,
            timeframe=timeframe,
            segment=segment,
            category=category,
            order_status=order_status,
            payment_method=payment_method,
        )
        df_m, _ = mgr.execute_query(sliced_q)
        if not df_m.empty:
            tail = df_m.tail(8)
            for col in [
                "total_net_revenue",
                "total_orders",
                "avg_order_value",
                "total_discounts",
                "pending_queue",
                "fulfilled_orders",
                "returned_orders",
            ]:
                series = [float(x or 0) for x in tail[col].tolist()]
                delta_str = ""
                is_pos = True
                if len(df_m) >= 2:
                    prev_v = float(df_m.iloc[-2][col] or 0)
                    curr_v = float(df_m.iloc[-1][col] or 0)
                    if prev_v > 0:
                        pct = ((curr_v - prev_v) / prev_v) * 100.0
                        is_pos = pct >= 0
                        if col in ("returned_orders", "pending_queue"):
                            is_pos = pct <= 0
                        delta_str = f"{pct:+.1f}% MoM"
                deltas[col] = {
                    "sparkline": series,
                    "delta": delta_str or (timeframe if timeframe != "All Time" else "Active"),
                    "positive": is_pos,
                }
    except Exception:
        pass
    return deltas


def _inject_where_clause(sql_str: str, condition: str) -> str:
    """Safely inject an AND/WHERE SQL predicate before GROUP BY / HAVING / ORDER BY / LIMIT."""
    if not condition:
        return sql_str
    clean = sql_str.strip().rstrip(";")
    if re.search(r"\bWHERE\b", clean, re.IGNORECASE):
        return re.sub(r"\bWHERE\b", f"WHERE ({condition}) AND ", clean, count=1, flags=re.IGNORECASE) + ";"
    m = re.search(r"\b(GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b", clean, re.IGNORECASE)
    if m:
        idx = m.start()
        return clean[:idx] + f" WHERE ({condition}) " + clean[idx:] + ";"
    return clean + f" WHERE ({condition});"


def _apply_ecommerce_slicers(
    sql_str: str,
    timeframe: str = "All Time",
    segment: str = "All Segments",
    category: str = "All Categories",
    order_status: str = "Default Active",
    payment_method: str = "All Methods",
) -> str:
    """Apply PowerBI-style interactive slicers onto preset E-Commerce SQL queries (orders, customers, reviews)."""
    has_orders = bool(re.search(r"\b(FROM|JOIN)\s+orders\b", sql_str, re.IGNORECASE))
    date_cutoff = {
        "Last 12 Months": "date((SELECT MAX(order_date) FROM orders), '-12 months')",
        "Last 6 Months": "date((SELECT MAX(order_date) FROM orders), '-6 months')",
        "Last 90 Days": "date((SELECT MAX(order_date) FROM orders), '-90 days')",
    }.get(timeframe)

    if not has_orders:
        # Handle customer-only queries (customer_cohorts) & review-only queries
        if re.search(r"\bFROM\s+customers\b", sql_str, re.IGNORECASE):
            if segment != "All Segments":
                seg_safe = segment.replace("'", "''")
                sql_str = _inject_where_clause(sql_str, f"customer_segment = '{seg_safe}'")
            if date_cutoff or category != "All Categories" or payment_method != "All Methods" or order_status != "Default Active":
                sub_preds = ["1=1"]
                if date_cutoff:
                    sub_preds.append(f"o_s.order_date >= {date_cutoff}")
                if payment_method != "All Methods":
                    sub_preds.append(f"o_s.payment_method = '{payment_method.replace(chr(39), chr(39)*2)}'")
                if order_status in ("Delivered", "Returned", "Cancelled", "Pending", "Processing", "Shipped"):
                    sub_preds.append(f"o_s.status = '{order_status}'")
                if category != "All Categories":
                    cat_safe = category.replace("'", "''")
                    sub_preds.append(
                        f"o_s.order_id IN (SELECT oi_s.order_id FROM order_items oi_s "
                        f"JOIN products p_s ON oi_s.product_id = p_s.product_id "
                        f"JOIN categories c_s ON p_s.category_id = c_s.category_id "
                        f"WHERE c_s.category_name = '{cat_safe}')"
                    )
                sql_str = _inject_where_clause(
                    sql_str,
                    f"customer_id IN (SELECT DISTINCT o_s.customer_id FROM orders o_s WHERE {' AND '.join(sub_preds)})",
                )
        elif re.search(r"\bFROM\s+reviews\b", sql_str, re.IGNORECASE):
            if date_cutoff:
                sql_str = _inject_where_clause(
                    sql_str,
                    f"review_date >= date((SELECT MAX(order_date) FROM orders), "
                    f"'{ {'Last 12 Months': '-12 months', 'Last 6 Months': '-6 months', 'Last 90 Days': '-90 days'}[timeframe] }')",
                )
            if segment != "All Segments":
                seg_safe = segment.replace("'", "''")
                sql_str = _inject_where_clause(
                    sql_str,
                    f"customer_id IN (SELECT customer_id FROM customers WHERE customer_segment = '{seg_safe}')",
                )
            if category != "All Categories":
                cat_safe = category.replace("'", "''")
                sql_str = _inject_where_clause(
                    sql_str,
                    f"product_id IN (SELECT p_r.product_id FROM products p_r JOIN categories c_r ON p_r.category_id = c_r.category_id WHERE c_r.category_name = '{cat_safe}')",
                )
        return sql_str

    p = "o." if re.search(r"\borders\s+o\b", sql_str, re.IGNORECASE) else ""

    if order_status == "All Orders":
        sql_str = re.sub(
            rf"\b{re.escape(p)}status\s+NOT\s+IN\s*\(\s*'Cancelled'\s*,\s*'Returned'\s*\)",
            "1=1",
            sql_str,
            flags=re.IGNORECASE,
        )
    elif order_status in ("Delivered", "Returned", "Cancelled", "Pending", "Processing", "Shipped"):
        sql_str = re.sub(
            rf"\b{re.escape(p)}status\s+NOT\s+IN\s*\(\s*'Cancelled'\s*,\s*'Returned'\s*\)",
            "1=1",
            sql_str,
            flags=re.IGNORECASE,
        )
        if not re.search(r"SELECT\s+status\s*,", sql_str, re.IGNORECASE):
            sql_str = _inject_where_clause(sql_str, f"{p}status = '{order_status}'")

    if date_cutoff:
        sql_str = _inject_where_clause(sql_str, f"{p}order_date >= {date_cutoff}")

    if segment != "All Segments":
        seg_safe = segment.replace("'", "''")
        if re.search(r"\bcustomers\s+c\b", sql_str, re.IGNORECASE):
            sql_str = _inject_where_clause(sql_str, f"c.customer_segment = '{seg_safe}'")
        else:
            sql_str = _inject_where_clause(
                sql_str,
                f"{p}customer_id IN (SELECT customer_id FROM customers WHERE customer_segment = '{seg_safe}')",
            )

    if category != "All Categories":
        cat_safe = category.replace("'", "''")
        sql_str = _inject_where_clause(
            sql_str,
            f"{p}order_id IN (SELECT oi_f.order_id FROM order_items oi_f "
            f"JOIN products p_f ON oi_f.product_id = p_f.product_id "
            f"JOIN categories c_f ON p_f.category_id = c_f.category_id "
            f"WHERE c_f.category_name = '{cat_safe}')",
        )

    if payment_method != "All Methods":
        pm_safe = payment_method.replace("'", "''")
        sql_str = _inject_where_clause(sql_str, f"{p}payment_method = '{pm_safe}'")

    return sql_str


def load_preset_dashboard(
    preset_id: str,
    timeframe: str = "All Time",
    segment: str = "All Segments",
    category: str = "All Categories",
    order_status: str = "Default Active",
    payment_method: str = "All Methods",
) -> ExecutiveDashboard:
    """Execute and assemble a pre-configured executive dashboard with full interactive slicers."""
    mgr = get_active_db_manager()
    if preset_id not in PRESET_DASHBOARDS:
        preset_id = "revenue_pnl"

    preset = PRESET_DASHBOARDS[preset_id]
    widgets: List[DashboardWidget] = []
    curr_info = get_active_currency_info(mgr)
    curr_sym = curr_info["symbol"]

    kpi_meta_map = _compute_ecommerce_kpi_deltas(
        mgr,
        preset_id,
        timeframe=timeframe,
        segment=segment,
        category=category,
        order_status=order_status,
        payment_method=payment_method,
    )

    for spec in preset["specs"]:
        try:
            sql_str = _apply_ecommerce_slicers(
                spec["sql"],
                timeframe=timeframe,
                segment=segment,
                category=category,
                order_status=order_status,
                payment_method=payment_method,
            )

            val = validate_sql(sql_str, dialect=mgr.dialect)
            df, _ = mgr.execute_query(val.sql)

            kpis = []
            if spec["chart_type"] == "kpi_cards" and not df.empty:
                row = df.iloc[0]
                icon_map = {
                    "total_net_revenue": "💰",
                    "total_orders": "🛍️",
                    "avg_order_value": "📊",
                    "total_discounts": "🏷️",
                    "pending_queue": "⏳",
                    "fulfilled_orders": "✅",
                    "returned_orders": "↩️",
                    "avg_delivery_days": "🚚",
                    "total_customers": "👥",
                    "vip_customers": "👑",
                    "premium_customers": "⭐",
                    "avg_tenure_days": "📅",
                }
                for col in df.columns:
                    val_data = row[col]
                    formatted = _format_kpi_value(col, val_data, currency_symbol=curr_sym)
                    extra = kpi_meta_map.get(col, {})
                    kpis.append({
                        "label": col.replace("_", " ").title(),
                        "value": formatted,
                        "icon": icon_map.get(col, "📈"),
                        "delta": extra.get("delta", f"{timeframe}"),
                        "positive": extra.get("positive", True),
                        "sparkline": extra.get("sparkline", []),
                    })

            w_title = spec["title"]
            if curr_info["code"] == "PKR":
                w_title = w_title.replace("($)", "(PKR Rs)")

            widgets.append(
                DashboardWidget(
                    title=w_title,
                    chart_type=spec["chart_type"],
                    sql=val.sql,
                    df=df,
                    x_col=spec.get("x_col"),
                    y_col=spec.get("y_col"),
                    description=spec.get("description", ""),
                    kpis=kpis,
                )
            )
        except Exception:
            continue

    # Add Top Performers Leaderboard table widgets across all preset dashboards
    leaderboard_queries = {
        "revenue_pnl": {
            "title": "Top Performing Products Leaderboard",
            "x_col": "product",
            "y_col": "revenue",
            "desc": "Highest revenue-generating SKUs ranked with live contribution bars.",
            "sql": """
                SELECT p.product_name AS product,
                       p.brand,
                       SUM(oi.quantity) AS units_sold,
                       ROUND(SUM(oi.subtotal), 2) AS revenue
                FROM order_items oi
                JOIN products p ON oi.product_id = p.product_id
                JOIN orders o ON oi.order_id = o.order_id
                WHERE o.status NOT IN ('Cancelled', 'Returned')
                GROUP BY p.product_id, p.product_name, p.brand
                ORDER BY revenue DESC
                LIMIT 6;
            """,
        },
        "operations_logistics": {
            "title": "Top Return-Volume Products Leaderboard",
            "x_col": "product",
            "y_col": "returned_units",
            "desc": "SKUs contributing the highest number of returned units.",
            "sql": """
                SELECT p.product_name AS product,
                       c.category_name AS category,
                       SUM(oi.quantity) AS returned_units,
                       ROUND(SUM(oi.subtotal), 2) AS returned_value
                FROM order_items oi
                JOIN orders o ON oi.order_id = o.order_id
                JOIN products p ON oi.product_id = p.product_id
                JOIN categories c ON p.category_id = c.category_id
                WHERE o.status = 'Returned'
                GROUP BY p.product_id, p.product_name, c.category_name
                ORDER BY returned_units DESC
                LIMIT 6;
            """,
        },
        "customer_cohorts": {
            "title": "Top High-Value Customers Leaderboard",
            "x_col": "customer",
            "y_col": "lifetime_spend",
            "desc": "Top customers ranked by cumulative net order spend.",
            "sql": """
                SELECT (c.first_name || ' ' || c.last_name) AS customer,
                       c.customer_segment AS segment,
                       COUNT(o.order_id) AS orders,
                       ROUND(SUM(o.total_amount), 2) AS lifetime_spend
                FROM customers c
                JOIN orders o ON c.customer_id = o.customer_id
                WHERE o.status NOT IN ('Cancelled', 'Returned')
                GROUP BY c.customer_id, customer, c.customer_segment
                ORDER BY lifetime_spend DESC
                LIMIT 6;
            """,
        },
    }

    if preset_id in leaderboard_queries:
        lb_cfg = leaderboard_queries[preset_id]
        try:
            lb_sql = _apply_ecommerce_slicers(
                lb_cfg["sql"],
                timeframe=timeframe,
                segment=segment,
                category=category,
                order_status=order_status,
                payment_method=payment_method,
            )
            val_lb = validate_sql(lb_sql, dialect=mgr.dialect)
            df_lb, _ = mgr.execute_query(val_lb.sql)
            if not df_lb.empty:
                widgets.append(
                    DashboardWidget(
                        title=lb_cfg["title"],
                        chart_type="table",
                        sql=val_lb.sql,
                        df=df_lb,
                        x_col=lb_cfg["x_col"],
                        y_col=lb_cfg["y_col"],
                        description=lb_cfg["desc"],
                    )
                )
        except Exception:
            pass

    return ExecutiveDashboard(
        title=preset["title"],
        subtitle=preset["subtitle"],
        widgets=widgets,
    )


def _apply_dynamic_slicers_to_sql(
    sql_str: str,
    slicer_filters: Optional[Dict[str, str]],
    date_slicer: Optional[Dict[str, str]],
    timeframe: str,
    mgr,
) -> str:
    """Deterministically apply active dataset slicers onto any generated SQL query."""
    schema = mgr.introspect_schema()
    # Map lowercase table name -> set of column names
    tbl_cols = {t.lower(): {c.name.lower() for c in info.columns} for t, info in schema.items()}

    # Find tables referenced in SQL
    ref_tables = [t for t in schema.keys() if re.search(rf"\b{re.escape(t)}\b", sql_str, re.IGNORECASE)]

    def _can_apply(col_name: str) -> bool:
        cl = col_name.lower()
        if not ref_tables:
            return False
        return any(cl in tbl_cols.get(rt.lower(), set()) for rt in ref_tables)

    out_sql = sql_str
    for col_name, val in (slicer_filters or {}).items():
        if val and val != "All" and _can_apply(col_name):
            safe_v = str(val).replace("'", "''")
            out_sql = _inject_where_clause(out_sql, f'TRIM("{col_name}") = \'{safe_v}\'')

    if date_slicer and timeframe and timeframe != "All Time":
        d_col = date_slicer["column"]
        d_tbl = date_slicer["table"]
        if _can_apply(d_col):
            offset = {
                "Last 12 Months": "-12 months",
                "Last 6 Months": "-6 months",
                "Last 90 Days": "-90 days",
                "Last 30 Days": "-30 days",
            }.get(timeframe)
            if offset:
                if mgr.dialect == "sqlite":
                    cond = f'"{d_col}" >= date((SELECT MAX("{d_col}") FROM "{d_tbl}"), \'{offset}\')'
                else:
                    cond = f'"{d_col}" >= (SELECT MAX("{d_col}") FROM "{d_tbl}")'
                out_sql = _inject_where_clause(out_sql, cond)

    return out_sql


def _build_kpi_list_from_df(df: pd.DataFrame) -> List[Dict[str, Any]]:
    kpis: List[Dict[str, Any]] = []
    if df is None or df.empty:
        return kpis
    row = df.iloc[0]
    icons_cycle = ["⚡", "📊", "💎", "🎯"]
    for k_idx, col in enumerate(df.columns[:4]):
        val_item = row[col]
        formatted = _format_kpi_value(col, val_item)
        kpis.append({
            "label": col.replace("_", " ").title(),
            "value": formatted,
            "icon": icons_cycle[k_idx % len(icons_cycle)],
            "delta": "Live DB Metric",
            "positive": True,
            "sparkline": [],
        })
    return kpis


def apply_slicers_to_dynamic_dashboard(
    base_dashboard: ExecutiveDashboard,
    slicer_filters: Optional[Dict[str, str]] = None,
    date_slicer: Optional[Dict[str, str]] = None,
    timeframe: str = "All Time",
    db_manager=None,
) -> ExecutiveDashboard:
    """Re-execute cached dynamic dashboard widget SQLs with active slicers in milliseconds."""
    mgr = db_manager or get_active_db_manager()
    updated_widgets: List[DashboardWidget] = []

    for w in base_dashboard.widgets:
        try:
            filtered_sql = _apply_dynamic_slicers_to_sql(
                w.sql,
                slicer_filters=slicer_filters,
                date_slicer=date_slicer,
                timeframe=timeframe,
                mgr=mgr,
            )
            val = validate_sql(filtered_sql, dialect=mgr.dialect)
            if val.is_valid:
                df_new, _ = mgr.execute_query(val.sql)
                kpis = _build_kpi_list_from_df(df_new) if w.chart_type == "kpi_cards" else []
                updated_widgets.append(
                    DashboardWidget(
                        title=w.title,
                        chart_type=w.chart_type,
                        sql=val.sql,
                        df=df_new,
                        x_col=w.x_col,
                        y_col=w.y_col,
                        description=w.description,
                        kpis=kpis,
                    )
                )
            else:
                updated_widgets.append(w)
        except Exception:
            updated_widgets.append(w)

    return ExecutiveDashboard(
        title=base_dashboard.title,
        subtitle=base_dashboard.subtitle,
        widgets=updated_widgets,
        status=base_dashboard.status,
        error=base_dashboard.error,
    )


def generate_dynamic_ai_dashboard(
    api_key: Optional[str] = None,
    slicer_filters: Optional[Dict[str, str]] = None,
    date_slicer: Optional[Dict[str, str]] = None,
    timeframe: str = "All Time",
) -> ExecutiveDashboard:
    """Generate an AI-driven 6-widget dashboard automatically tailored to ANY connected database."""
    from agent import _call_genai_with_retry, _get_client
    mgr = get_active_db_manager()
    schema_prompt = mgr.generate_dynamic_schema_prompt()
    curr_info = get_active_currency_info(mgr)

    dashboard_prompt = f"""
{schema_prompt}

Active Dataset Currency: {curr_info['label']} (If adding currency unit in a title, use `({curr_info['symbol'].strip()})`, NEVER put `($)` if currency is PKR).

You are an Executive Business Intelligence Architect.
Analyze the schema of this connected database and design a rich Executive Dashboard with EXACTLY 6 widgets:
1. Widget 1: "Executive KPI Card" - 4 high-level counts, totals, or averages (use whole integers for days/counts/units). Chart type: "kpi_cards".
2. Widget 2: "Primary Time Series or Volume Trend" - Trends over time (or primary sequential metric), MUST use `GROUP BY` on `x_col` so dates/periods are strictly unique. Chart type: "area" or "line".
3. Widget 3: "Primary Categorical Comparison" - Top categories/dimensions, MUST use `GROUP BY TRIM(x_col)` + `SUM/AVG/COUNT` with `ORDER BY y_col DESC LIMIT 10` so categories have ZERO duplicates. Chart type: "bar".
4. Widget 4: "Secondary Metric Breakdown" - Different categorical dimension or segment comparison, MUST use `GROUP BY TRIM(x_col)` + `SUM/AVG/COUNT` with `ORDER BY y_col DESC LIMIT 10`. Chart type: "bar".
5. Widget 5: "Status or Share Distribution" - Proportion of total, MUST use `GROUP BY TRIM(x_col)` + `COUNT/SUM` with `ORDER BY y_col DESC LIMIT 8` so pie slices have ZERO duplicate labels. Chart type: "pie".
6. Widget 6: "Top Performers Leaderboard" - Ranked top 6 distinct items/entities/records with 2-4 clean columns ordered by the main numeric KPI DESC LIMIT 6. Chart type: "table".

Return a valid JSON list of 6 objects with this EXACT structure:
[
  {{
    "title": "Widget Title",
    "chart_type": "kpi_cards" | "line" | "area" | "bar" | "pie" | "table",
    "sql": "SELECT ... FROM ...",
    "x_col": "column_for_x_axis_or_name",
    "y_col": "column_for_y_axis_or_metric",
    "description": "Brief business insight description"
  }},
  ...
]
Respond ONLY with the JSON array.
"""

    client = _get_client(api_key)
    try:
        raw_json_text = _call_genai_with_retry(
            client=client,
            model=MODEL_NAME,
            contents=dashboard_prompt,
            config={
                "system_instruction": "You are a Chief BI Architect. Output only valid JSON.",
                "temperature": 0.1,
                "max_output_tokens": 3000,
            },
        )
        match = re.search(r"\[[\s\S]*?\]", raw_json_text)
        if match:
            specs = json.loads(match.group(0))
        else:
            specs = []
    except Exception as exc:
        return ExecutiveDashboard(
            title=f"Dashboard: {mgr.config.custom_name}",
            subtitle="Could not auto-generate dashboard widgets.",
            widgets=[],
            status="error",
            error=str(exc),
        )

    widgets: List[DashboardWidget] = []
    for s in specs[:6]:
        try:
            val = validate_sql(s["sql"], dialect=mgr.dialect)
            if val.is_valid:
                df, _ = mgr.execute_query(val.sql)
                kpis = _build_kpi_list_from_df(df) if s["chart_type"] == "kpi_cards" else []

                widgets.append(
                    DashboardWidget(
                        title=s["title"],
                        chart_type=s["chart_type"],
                        sql=val.sql,
                        df=df,
                        x_col=s.get("x_col") or (df.columns[0] if len(df.columns) > 0 else None),
                        y_col=s.get("y_col") or (df.columns[1] if len(df.columns) > 1 else None),
                        description=s.get("description", ""),
                        kpis=kpis,
                    )
                )
        except Exception:
            continue

    # Guaranteed fallback: ensure EVERY uploaded CSV / custom DB gets a Leaderboard widget
    if not any(w.chart_type == "table" for w in widgets):
        try:
            schema_dict = mgr.introspect_schema()
            if schema_dict:
                # Pick table with most rows
                primary_t = max(schema_dict.values(), key=lambda t: t.row_count)
                df_sample = mgr.get_table_dataframe(primary_t.name, limit=200)
                if not df_sample.empty:
                    num_cols = [
                        c for c in df_sample.select_dtypes(include=["number"]).columns
                        if not c.lower().endswith("_id") and c.lower() != "id"
                    ]
                    cat_cols = [c for c in df_sample.columns if c not in num_cols]
                    if num_cols:
                        metric_c = num_cols[0]
                        label_c = cat_cols[0] if cat_cols else df_sample.columns[0]
                        sel_cols = [c for c in [label_c] + cat_cols[1:2] + num_cols[:2] if c in df_sample.columns]
                        # Deduplicate preserving order
                        sel_cols = list(dict.fromkeys(sel_cols))
                        cols_sql = ", ".join([f'"{c}"' for c in sel_cols])
                        fb_sql = f'SELECT {cols_sql} FROM "{primary_t.name}" WHERE "{metric_c}" IS NOT NULL ORDER BY "{metric_c}" DESC LIMIT 6'
                        val_fb = validate_sql(fb_sql, dialect=mgr.dialect)
                        if val_fb.is_valid:
                            df_fb, _ = mgr.execute_query(val_fb.sql)
                            if not df_fb.empty:
                                widgets.append(
                                    DashboardWidget(
                                        title=f"Top Performing {primary_t.name.replace('_', ' ').title()} Leaderboard",
                                        chart_type="table",
                                        sql=val_fb.sql,
                                        df=df_fb,
                                        x_col=label_c,
                                        y_col=metric_c,
                                        description=f"Top 6 records ranked by {metric_c.replace('_', ' ')} with live contribution bars.",
                                    )
                                )
        except Exception:
            pass

    base_dash = ExecutiveDashboard(
        title=f"Executive Intelligence Dashboard ({mgr.config.custom_name})",
        subtitle=f"AI-generated analytics dynamically tailored to the '{mgr.config.custom_name}' schema.",
        widgets=widgets,
    )
    if (slicer_filters and any(v != "All" for v in slicer_filters.values())) or (date_slicer and timeframe != "All Time"):
        return apply_slicers_to_dynamic_dashboard(
            base_dash,
            slicer_filters=slicer_filters,
            date_slicer=date_slicer,
            timeframe=timeframe,
            db_manager=mgr,
        )
    return base_dash
