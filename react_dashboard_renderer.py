"""React-Grade SaaS Bento-Grid Dashboard Renderer.

Renders ExecutiveDashboards and custom pinned widgets into a modern, cohesive
React / Tremor / Stripe-inspired dark-mode Bento UI using Chart.js 4 + SVG sparklines.
Includes full HTML-escaping and safe JSON serialization for all dynamic database values.
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional

import pandas as pd

from dashboard_generator import DashboardWidget, ExecutiveDashboard
from db_manager import get_active_currency_info


def _svg_sparkline(values: List[float], positive: bool = True) -> str:
    """Build a crisp inline SVG sparkline with soft gradient fill."""
    if not values or len(values) < 2:
        # Subtle decorative flat-up trend line if no history series
        values = [42, 45, 44, 48, 52, 55, 58]

    w, h = 110, 34
    pad = 3
    mn, mx = min(values), max(values)
    span = (mx - mn) if (mx - mn) > 1e-9 else 1.0

    pts = []
    for i, v in enumerate(values):
        x = pad + (i / max(len(values) - 1, 1)) * (w - 2 * pad)
        y = h - pad - ((v - mn) / span) * (h - 2 * pad)
        pts.append((round(x, 1), round(y, 1)))

    line_d = " ".join([f"{'M' if idx == 0 else 'L'}{x},{y}" for idx, (x, y) in enumerate(pts)])
    area_d = f"{line_d} L{pts[-1][0]},{h} L{pts[0][0]},{h} Z"
    stroke = "#34D399" if positive else "#F87171"
    grad_id = f"sg_{abs(hash((tuple(values), positive))) % 999999}"

    return f"""
    <svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" fill="none" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{stroke}" stop-opacity="0.32"/>
          <stop offset="100%" stop-color="{stroke}" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <path d="{area_d}" fill="url(#{grad_id})"/>
      <path d="{line_d}" stroke="{stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="{pts[-1][0]}" cy="{pts[-1][1]}" r="2.8" fill="{stroke}"/>
    </svg>
    """


def deduplicate_chart_dataframe(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    chart_type: str = "bar",
    max_items: Optional[int] = None,
) -> pd.DataFrame:
    """Clean, deduplicate, and aggregate chart data so X-axis / Pie slices never show duplicate labels.

    Aggregates duplicate categories BEFORE slicing top-N, using mean for rate/avg/pct metrics
    and sum for volume/revenue/count metrics.
    """
    if df is None or df.empty or x_col not in df.columns or y_col not in df.columns:
        return df

    work = df[[x_col, y_col]].copy()
    work["_x_label"] = work[x_col].fillna("Unknown").astype(str).str.strip()
    work.loc[work["_x_label"] == "", "_x_label"] = "Unknown"
    # Case-insensitive grouping key while keeping cleanest display casing
    work["_x_key"] = work["_x_label"].str.lower()
    work[y_col] = pd.to_numeric(work[y_col], errors="coerce").fillna(0.0)

    if work["_x_key"].duplicated().any():
        yl = str(y_col).lower()
        use_mean = any(k in yl for k in ("avg", "mean", "rate", "pct", "percent", "margin", "ratio", "rating", "score", "days"))
        agg_fn = "mean" if use_mean else "sum"
        grouped = work.groupby("_x_key", sort=False, as_index=False).agg(
            **{
                x_col: ("_x_label", "first"),
                y_col: (y_col, agg_fn),
            }
        )
        grouped[y_col] = grouped[y_col].round(2)
        work = grouped[[x_col, y_col]]
    else:
        work[x_col] = work["_x_label"]
        work = work[[x_col, y_col]]

    if chart_type in ("bar", "pie"):
        work = work.sort_values(by=y_col, ascending=False, kind="stable").reset_index(drop=True)
        limit = max_items or (8 if chart_type == "pie" else 20)
        if chart_type == "pie" and len(work) > limit:
            top_part = work.iloc[: limit - 1].copy()
            other_val = round(float(work.iloc[limit - 1 :][y_col].sum()), 2)
            if other_val > 0:
                other_row = pd.DataFrame([{x_col: "Other", y_col: other_val}])
                work = pd.concat([top_part, other_row], ignore_index=True)
            else:
                work = top_part
        elif len(work) > limit:
            work = work.head(limit)
    elif chart_type in ("line", "area"):
        # Preserve chronological order if dates/months, or sort cleanly
        work = work.sort_values(by=x_col, ascending=True, kind="stable").reset_index(drop=True)

    return work


def _prepare_chart_payload(widget: DashboardWidget, chart_id: str) -> Optional[Dict[str, Any]]:
    """Convert widget DataFrame into a clean Chart.js configuration payload."""
    df = widget.df
    if df is None or df.empty:
        return None

    x_col = widget.x_col if widget.x_col in df.columns else df.columns[0]
    y_col = widget.y_col if widget.y_col in df.columns else (df.columns[1] if len(df.columns) > 1 else df.columns[0])

    work_df = deduplicate_chart_dataframe(df, x_col, y_col, chart_type=widget.chart_type, max_items=24 if widget.chart_type != "pie" else 8)
    labels = [str(v) for v in work_df[x_col].tolist()]
    raw_vals = pd.to_numeric(work_df[y_col], errors="coerce").fillna(0.0).tolist()
    values = [round(float(v), 2) for v in raw_vals]

    yl = str(y_col).lower()
    is_pct = any(k in yl for k in ("pct", "rate", "margin", "percent"))
    is_int = any(k in yl for k in (
        "count", "orders", "customers", "units", "items", "quantity", "qty",
        "records", "users", "days", "day", "tenure", "age", "years", "months",
        "weeks", "hours", "stock", "rank", "queue",
    ))
    is_currency = (not is_pct) and (not is_int or any(k in yl for k in ("revenue", "amount", "spend", "profit", "cost", "price", "bill", "salary", "order_value"))) and any(
        k in yl for k in ("revenue", "amount", "price", "cost", "profit", "discount", "value", "spend", "bill", "salary")
    )
    if is_int and not is_currency and not is_pct:
        values = [int(round(v)) for v in values]

    return {
        "id": chart_id,
        "type": widget.chart_type,
        "title": widget.title,
        "description": widget.description,
        "xLabel": str(x_col).replace("_", " ").title(),
        "yLabel": str(y_col).replace("_", " ").title(),
        "labels": labels,
        "values": values,
        "isCurrency": is_currency,
        "isPct": is_pct,
        "isInt": is_int and not is_currency and not is_pct,
    }


def _render_leaderboard_html(widget: DashboardWidget, currency_symbol: str = "$") -> str:
    """Render a sleek React-style leaderboard table card with inline contribution bars."""
    df = widget.df.head(6).copy()
    if df.empty:
        return ""

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    val_col = widget.y_col if widget.y_col in df.columns else (num_cols[-1] if num_cols else df.columns[-1])
    max_val = max(pd.to_numeric(df[val_col], errors="coerce").fillna(0).max(), 1e-6)

    headers = "".join([f"<th>{html.escape(str(c).replace('_', ' ').title())}</th>" for c in df.columns])
    rows_html = ""
    for rank, (_, r) in enumerate(df.iterrows(), 1):
        cells = ""
        v_num = float(pd.to_numeric(r[val_col], errors="coerce") or 0.0)
        bar_pct = min(100.0, max(4.0, (v_num / max_val) * 100.0))

        for c in df.columns:
            cell_val = r[c]
            cl = str(c).lower()
            is_int_c = any(k in cl for k in ("count", "orders", "customers", "units", "items", "quantity", "qty", "days", "day", "tenure", "age", "stock", "rank"))
            if isinstance(cell_val, (int, float)) and not pd.isna(cell_val):
                if any(k in cl for k in ("revenue", "amount", "price", "cost", "profit", "value", "spend", "bill", "salary")) and not is_int_c:
                    fmt = f"{currency_symbol}{float(cell_val):,.2f}"
                elif "pct" in cl or "rate" in cl or "margin" in cl or "percent" in cl:
                    fmt = f"{float(cell_val):.1f}%"
                elif is_int_c or float(cell_val).is_integer():
                    fmt = f"{int(round(float(cell_val))):,}"
                else:
                    fmt = f"{float(cell_val):,.1f}"
            else:
                fmt = html.escape(str(cell_val))

            if c == val_col:
                cells += f"""
                <td>
                    <div class="lb-val-wrap">
                        <span class="lb-num">{fmt}</span>
                        <div class="lb-bar-bg"><div class="lb-bar-fill" style="width:{bar_pct:.1f}%"></div></div>
                    </div>
                </td>
                """
            elif c == df.columns[0]:
                cells += f"<td><span class='rank-pill'>#{rank}</span> <span class='lb-name'>{fmt}</span></td>"
            else:
                cells += f"<td class='lb-muted'>{fmt}</td>"

        rows_html += f"<tr>{cells}</tr>"

    return f"""
    <div class="bento-card bento-span-2">
        <div class="card-head">
            <div>
                <div class="card-title">{html.escape(widget.title)}</div>
                <div class="card-sub">{html.escape(widget.description)}</div>
            </div>
            <span class="type-pill pill-table">LEADERBOARD</span>
        </div>
        <div class="table-wrap">
            <table class="pro-table">
                <thead><tr>{headers}</tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
    </div>
    """


DASHBOARD_COLOR_THEMES: Dict[str, Dict[str, Any]] = {
    "🔥 Ink Navy & Electric Coral (Brand)": {
        "primary": "#FF5B55",
        "secondary": "#63B8FF",
        "bar_bottom": "#A78BFA",
        "area_rgba": "rgba(99, 184, 255, 0.30)",
        "line_rgba": "rgba(255, 91, 85, 0.28)",
        "glow": "rgba(255, 91, 85, 0.24)",
        "palette": ["#FF5B55", "#63B8FF", "#35C99A", "#A78BFA", "#F59E0B", "#38BDF8", "#F472B6", "#8491A5"],
        "light": False,
    },
    "🤍 Pearl White Daylight (Brand Light)": {
        "primary": "#FF5B55",
        "secondary": "#63B8FF",
        "bar_bottom": "#101827",
        "area_rgba": "rgba(99, 184, 255, 0.24)",
        "line_rgba": "rgba(255, 91, 85, 0.22)",
        "glow": "rgba(16, 24, 39, 0.14)",
        "palette": ["#FF5B55", "#2563EB", "#10B981", "#8B5CF6", "#D97706", "#0284C7", "#DB2777", "#475569"],
        "light": True,
    },
    "🌌 Midnight Cyan & Indigo": {
        "primary": "#38BDF8",
        "secondary": "#818CF8",
        "bar_bottom": "#4338CA",
        "area_rgba": "rgba(129, 140, 248, 0.40)",
        "line_rgba": "rgba(56, 189, 248, 0.36)",
        "glow": "rgba(56, 189, 248, 0.28)",
        "palette": ["#38BDF8", "#818CF8", "#34D399", "#FBBF24", "#F472B6", "#A78BFA", "#2DD4BF", "#FB7185"],
        "light": False,
    },
    "💎 Emerald Matrix": {
        "primary": "#10B981",
        "secondary": "#14B8A6",
        "bar_bottom": "#047857",
        "area_rgba": "rgba(20, 184, 166, 0.38)",
        "line_rgba": "rgba(16, 185, 129, 0.36)",
        "glow": "rgba(16, 185, 129, 0.28)",
        "palette": ["#10B981", "#14B8A6", "#34D399", "#38BDF8", "#A3E635", "#2DD4BF", "#FBBF24", "#6EE7B7"],
        "light": False,
    },
    "🔥 Sunset Coral & Gold": {
        "primary": "#F59E0B",
        "secondary": "#F43F5E",
        "bar_bottom": "#BE123C",
        "area_rgba": "rgba(244, 63, 94, 0.36)",
        "line_rgba": "rgba(245, 158, 11, 0.36)",
        "glow": "rgba(245, 158, 11, 0.28)",
        "palette": ["#F59E0B", "#F43F5E", "#FB923C", "#FBBF24", "#EC4899", "#FB7185", "#38BDF8", "#A78BFA"],
        "light": False,
    },
    "👑 Royal Violet & Magenta": {
        "primary": "#A855F7",
        "secondary": "#EC4899",
        "bar_bottom": "#7E22CE",
        "area_rgba": "rgba(236, 72, 153, 0.36)",
        "line_rgba": "rgba(168, 85, 247, 0.38)",
        "glow": "rgba(168, 85, 247, 0.30)",
        "palette": ["#A855F7", "#EC4899", "#C084FC", "#F472B6", "#818CF8", "#38BDF8", "#FBBF24", "#34D399"],
        "light": False,
    },
    "🌊 Deep Ocean Sapphire": {
        "primary": "#3B82F6",
        "secondary": "#06B6D4",
        "bar_bottom": "#1D4ED8",
        "area_rgba": "rgba(6, 182, 212, 0.38)",
        "line_rgba": "rgba(59, 130, 246, 0.38)",
        "glow": "rgba(59, 130, 246, 0.28)",
        "palette": ["#3B82F6", "#06B6D4", "#60A5FA", "#22D3EE", "#818CF8", "#34D399", "#93C5FD", "#38BDF8"],
        "light": False,
    },
    "☀️ Executive Daylight (Light)": {
        "primary": "#0284C7",
        "secondary": "#4F46E5",
        "bar_bottom": "#3730A3",
        "area_rgba": "rgba(79, 70, 229, 0.22)",
        "line_rgba": "rgba(2, 132, 199, 0.24)",
        "glow": "rgba(2, 132, 199, 0.18)",
        "palette": ["#0284C7", "#4F46E5", "#059669", "#D97706", "#DB2777", "#7C3AED", "#0D9488", "#E11D48"],
        "light": True,
    },
}


def build_react_bento_dashboard_html(
    dashboard: ExecutiveDashboard,
    db_name: str,
    filter_summary: str = "Live Replica",
    pinned_widgets: Optional[List[Dict[str, Any]]] = None,
    standalone_export: bool = False,
    color_theme: str = "🔥 Ink Navy & Electric Coral (Brand)",
    currency_symbol: Optional[str] = None,
) -> tuple[str, int]:
    """Generate complete standalone HTML/CSS/JS for the React-style Bento Dashboard.

    When `standalone_export=True`, wraps the dashboard with a dark 3D page backdrop,
    export timestamp, and a Print / Save-as-PDF button suitable for sharing via email.

    Returns (html_string, recommended_iframe_height_px).
    """
    kpi_widgets = [w for w in dashboard.widgets if w.chart_type == "kpi_cards"]
    other_widgets = [w for w in dashboard.widgets if w.chart_type != "kpi_cards"]

    # Append custom pinned widgets from Analyst Chat if present
    if pinned_widgets:
        for pw in pinned_widgets:
            if pw.get("df") is not None and not pw["df"].empty:
                other_widgets.append(
                    DashboardWidget(
                        title=f"📌 {pw.get('title', 'Pinned Insight')}",
                        chart_type=pw.get("chart_type", "bar"),
                        sql="",
                        df=pw["df"],
                        x_col=pw.get("x_col"),
                        y_col=pw.get("y_col"),
                        description=pw.get("summary", "Pinned from Executive Analyst Chat."),
                    )
                )

    # 1. KPI Cards HTML
    kpis_flat: List[Dict[str, Any]] = []
    for kw in kpi_widgets:
        kpis_flat.extend(kw.kpis or [])

    kpi_cards_html = ""
    if kpis_flat:
        cards = []
        for idx, k in enumerate(kpis_flat[:4]):
            is_pos = k.get("positive", True)
            delta_txt = html.escape(str(k.get("delta", "Live Metric")))
            arrow = "▲" if is_pos else "▼"
            trend_cls = "trend-up" if is_pos else "trend-down"
            icon = html.escape(str(k.get("icon", "📊")))
            spark = _svg_sparkline(k.get("sparkline", []), positive=is_pos)

            cards.append(f"""
            <div class="kpi-bento">
                <div class="kpi-top">
                    <span class="kpi-icon">{icon}</span>
                    <span class="trend-pill {trend_cls}">{arrow} {delta_txt}</span>
                </div>
                <div class="kpi-label">{html.escape(str(k.get('label', 'Metric')))}</div>
                <div class="kpi-bottom">
                    <div class="kpi-val">{html.escape(str(k.get('value', '0')))}</div>
                    <div class="kpi-spark">{spark}</div>
                </div>
            </div>
            """)
        kpi_cards_html = f'<div class="kpi-grid">{"".join(cards)}</div>'

    # 2. Bento Charts & Tables HTML + Chart.js Payloads
    chart_configs: List[Dict[str, Any]] = []
    bento_items_html: List[str] = []

    chart_widgets_only = [w for w in other_widgets if w.chart_type != "table"]
    table_widgets_only = [w for w in other_widgets if w.chart_type == "table"]

    for idx, w in enumerate(chart_widgets_only):
        cid = f"chart_canvas_{idx}"
        payload = _prepare_chart_payload(w, cid)
        if not payload:
            continue
        chart_configs.append(payload)

        # Make first line/area hero chart span 2 columns if there are >= 3 charts
        span_cls = "bento-span-2" if (idx == 0 and len(chart_widgets_only) >= 3) else ""
        badge_map = {
            "line": ("TREND", "pill-cyan"),
            "area": ("AREA CURVE", "pill-indigo"),
            "bar": ("COMPARISON", "pill-emerald"),
            "pie": ("SHARE SPLIT", "pill-amber"),
        }
        b_label, b_cls = badge_map.get(w.chart_type, ("ANALYTICS", "pill-cyan"))
        canvas_h = "290px" if span_cls else "265px"

        bento_items_html.append(f"""
        <div class="bento-card {span_cls}">
            <div class="card-head">
                <div>
                    <div class="card-title">{html.escape(w.title)}</div>
                    <div class="card-sub">{html.escape(w.description)}</div>
                </div>
                <span class="type-pill {b_cls}">{b_label}</span>
            </div>
            <div class="canvas-box" style="height:{canvas_h};">
                <canvas id="{cid}"></canvas>
            </div>
        </div>
        """)

    curr_sym = currency_symbol if currency_symbol is not None else get_active_currency_info()["symbol"]
    for tw in table_widgets_only:
        bento_items_html.append(_render_leaderboard_html(tw, currency_symbol=curr_sym))

    # Estimate dynamic iframe height cleanly so there is no clipping or extra scrollbar
    rows_count = max(1, (len(chart_widgets_only) + 1) // 2 + (1 if len(chart_widgets_only) >= 3 else 0))
    est_height = 145 + (175 if kpis_flat else 0) + (rows_count * 355) + (len(table_widgets_only) * 340) + 60
    est_height = max(560, min(est_height, 2600))

    charts_json = json.dumps(chart_configs)
    from datetime import datetime as _dt
    export_ts = _dt.now().strftime("%Y-%m-%d %H:%M")

    th = DASHBOARD_COLOR_THEMES.get(color_theme, DASHBOARD_COLOR_THEMES["🔥 Ink Navy & Electric Coral (Brand)"])
    is_light = th["light"]
    th_primary = th["primary"]
    th_secondary = th["secondary"]
    th_bar_bottom = th["bar_bottom"]
    th_glow = th["glow"]
    th_palette_json = json.dumps(th["palette"])
    th_area_rgba = th["area_rgba"]
    th_line_rgba = th["line_rgba"]
    tick_color = "#526075" if is_light else "#8491A5"
    legend_color = "#101827" if is_light else "#F5F3EF"
    grid_line_color = "rgba(16, 24, 39, 0.08)" if is_light else "rgba(38, 52, 73, 0.65)"
    donut_border = "#FFFFFF" if is_light else "#101827"
    tooltip_bg = "#FFFFFF" if is_light else "#0B1220"

    if is_light:
        body_bg_css = (
            "background: #F5F3EF; padding: 24px 30px 36px 30px; max-width: 1380px; margin: 0 auto;"
            if standalone_export
            else "background: #F5F3EF; border-radius: 18px; padding: 18px;"
        )
    else:
        body_bg_css = (
            """
            background:
                radial-gradient(circle at 12% 8%, rgba(255, 91, 85, 0.10) 0%, transparent 38%),
                radial-gradient(circle at 88% 14%, rgba(99, 184, 255, 0.12) 0%, transparent 40%),
                #0B1220;
            padding: 28px 36px 40px 36px;
            max-width: 1380px;
            margin: 0 auto;
            """
            if standalone_export
            else "background: transparent; padding: 4px 2px 18px 2px;"
        )

    theme_override_css = (
        f"""
        body {{ color: #0F172A !important; }}
        .dash-header {{ background: linear-gradient(135deg, #FFFFFF, #F1F5F9) !important; border-color: #CBD5E1 !important; box-shadow: 0 8px 24px rgba(15,23,42,0.08); }}
        .dash-title {{ background: linear-gradient(90deg, #0F172A, {th_primary}) !important; -webkit-background-clip: text !important; -webkit-text-fill-color: transparent !important; }}
        .dash-sub, .kpi-label, .card-sub, .lb-muted {{ color: #475569 !important; }}
        .kpi-bento, .bento-card {{ background: #FFFFFF !important; border: 1px solid #E2E8F0 !important; box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08) !important; }}
        .kpi-bento::before {{ background: linear-gradient(90deg, {th_primary}, {th_secondary}) !important; }}
        .kpi-val, .card-title, .lb-name {{ color: #0F172A !important; }}
        .pro-table th {{ color: #475569 !important; border-color: #E2E8F0 !important; }}
        .pro-table td {{ color: #1E293B !important; border-color: #F1F5F9 !important; }}
        .lb-num {{ color: {th_primary} !important; }}
        .lb-bar-fill {{ background: linear-gradient(90deg, {th_primary}, {th_secondary}) !important; }}
        .meta-chip {{ background: rgba(2,132,199,0.1) !important; color: {th_primary} !important; border-color: rgba(2,132,199,0.25) !important; }}
        """
        if is_light
        else f"""
        .dash-title {{ background: linear-gradient(90deg, #F8FAFC, {th_primary}) !important; -webkit-background-clip: text !important; -webkit-text-fill-color: transparent !important; }}
        .kpi-bento::before {{ background: linear-gradient(90deg, {th_primary}, {th_secondary}) !important; }}
        .kpi-bento:hover {{ border-color: {th_primary} !important; box-shadow: 0 20px 40px rgba(2, 6, 23, 0.65), 0 0 24px {th_glow} !important; }}
        .bento-card:hover {{ border-color: {th_secondary} !important; }}
        .lb-num {{ color: {th_primary} !important; }}
        .lb-bar-fill {{ background: linear-gradient(90deg, {th_primary}, {th_secondary}) !important; }}
        .meta-chip {{ color: {th_primary} !important; border-color: {th_glow} !important; }}
        """
    )

    print_btn_html = (
        f'<span class="meta-chip">🕒 {export_ts}</span>'
        f'<button class="print-btn no-print" onclick="window.print()">🖨️ Print / Save PDF</button>'
        if standalone_export
        else ""
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(dashboard.title)} — {html.escape(filter_summary)}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    {body_bg_css}
    color: #F8FAFC;
    -webkit-font-smoothing: antialiased;
  }}
  .print-btn {{
    background: linear-gradient(135deg, #38BDF8, #6366F1);
    color: #FFFFFF;
    border: none;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    cursor: pointer;
    box-shadow: 0 4px 12px rgba(56, 189, 248, 0.35);
  }}
  .print-btn:hover {{ opacity: 0.92; }}
  @media print {{
    .no-print {{ display: none !important; }}
    body {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .bento-card, .kpi-bento {{ break-inside: avoid; page-break-inside: avoid; }}
  }}
  {theme_override_css}

  /* Top SaaS Header Bar */
  .dash-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 18px 24px;
    margin-bottom: 18px;
    backdrop-filter: blur(12px);
  }}
  .dash-title {{
    font-size: 1.32rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #F8FAFC, #38BDF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .dash-sub {{
    font-size: 0.84rem;
    color: #94A3B8;
    margin-top: 3px;
  }}
  .header-pills {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
  }}
  .live-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.32);
    color: #34D399;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
  }}
  .live-dot {{
    width: 7px; height: 7px; border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 8px #34D399;
    animation: pulse 1.8s infinite;
  }}
  @keyframes pulse {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.45; transform: scale(0.85); }}
  }}
  .meta-chip {{
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.25);
    color: #7DD3FC;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
  }}

  /* 4-Col 3D Glassmorphic KPI Bento Row */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 18px;
    perspective: 1100px;
  }}
  @media (max-width: 1000px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .kpi-bento {{
    background: linear-gradient(155deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.72));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-top: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 18px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
    transform-style: preserve-3d;
    box-shadow: 0 12px 28px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255,255,255,0.08);
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
  }}
  .kpi-bento::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #38BDF8, #818CF8, #C084FC);
    opacity: 0.85;
  }}
  .kpi-bento:hover {{
    transform: translateY(-5px) rotateX(3deg);
    border-color: rgba(56, 189, 248, 0.52);
    box-shadow: 0 20px 40px rgba(2, 6, 23, 0.65), 0 0 24px rgba(56, 189, 248, 0.18);
  }}
  .kpi-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }}
  .kpi-icon {{
    width: 34px; height: 34px;
    border-radius: 10px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.22);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem;
  }}
  .trend-pill {{
    font-size: 0.71rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
  }}
  .trend-up {{
    background: rgba(16, 185, 129, 0.15);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.28);
  }}
  .trend-down {{
    background: rgba(239, 68, 68, 0.15);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.28);
  }}
  .kpi-label {{
    font-size: 0.74rem;
    font-weight: 600;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
  }}
  .kpi-bottom {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 8px;
  }}
  .kpi-val {{
    font-size: 1.55rem;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    line-height: 1.1;
  }}

  /* Main Bento Charts Grid */
  .bento-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }}
  @media (max-width: 900px) {{
    .bento-grid {{ grid-template-columns: 1fr; }}
    .bento-span-2 {{ grid-column: span 1 !important; }}
  }}
  .bento-card {{
    background: linear-gradient(160deg, rgba(15, 23, 42, 0.94), rgba(17, 24, 39, 0.9));
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
    padding: 18px 20px;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }}
  .bento-card:hover {{
    border-color: rgba(129, 140, 248, 0.35);
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.4);
  }}
  .bento-span-2 {{
    grid-column: span 2;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 14px;
  }}
  .card-title {{
    font-size: 1.0rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
  }}
  .card-sub {{
    font-size: 0.78rem;
    color: #94A3B8;
    margin-top: 2px;
  }}
  .type-pill {{
    font-size: 0.66rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    letter-spacing: 0.06em;
    white-space: nowrap;
  }}
  .pill-cyan {{ background: rgba(56,189,248,0.14); color:#38BDF8; border:1px solid rgba(56,189,248,0.3); }}
  .pill-indigo {{ background: rgba(129,140,248,0.15); color:#A5B4FC; border:1px solid rgba(129,140,248,0.3); }}
  .pill-emerald {{ background: rgba(16,185,129,0.14); color:#34D399; border:1px solid rgba(16,185,129,0.3); }}
  .pill-amber {{ background: rgba(245,158,11,0.15); color:#FBBF24; border:1px solid rgba(245,158,11,0.3); }}
  .pill-table {{ background: rgba(244,114,182,0.14); color:#F472B6; border:1px solid rgba(244,114,182,0.3); }}

  .canvas-box {{
    position: relative;
    width: 100%;
  }}

  /* Pro Leaderboard Table */
  .table-wrap {{ overflow-x: auto; }}
  .pro-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
  }}
  .pro-table th {{
    text-align: left;
    color: #94A3B8;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 8px 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.15);
  }}
  .pro-table td {{
    padding: 10px 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    color: #E2E8F0;
  }}
  .pro-table tr:hover td {{
    background: rgba(56, 189, 248, 0.06);
  }}
  .rank-pill {{
    display: inline-block;
    background: rgba(99, 102, 241, 0.18);
    color: #A5B4FC;
    font-weight: 700;
    font-size: 0.72rem;
    padding: 2px 7px;
    border-radius: 6px;
    margin-right: 6px;
  }}
  .lb-name {{ font-weight: 600; color: #F8FAFC; }}
  .lb-muted {{ color: #94A3B8; }}
  .lb-val-wrap {{ display: flex; align-items: center; gap: 10px; }}
  .lb-num {{ font-weight: 700; color: #38BDF8; min-width: 88px; }}
  .lb-bar-bg {{
    flex: 1; height: 6px; border-radius: 999px;
    background: rgba(148, 163, 184, 0.15);
    overflow: hidden; min-width: 70px;
  }}
  .lb-bar-fill {{
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #38BDF8, #818CF8);
  }}
</style>
</head>
<body>
  <div class="dash-header">
    <div>
      <div class="dash-title">{html.escape(dashboard.title)}</div>
      <div class="dash-sub">{html.escape(dashboard.subtitle)}</div>
    </div>
    <div class="header-pills">
      <span class="live-chip"><span class="live-dot"></span> LIVE SQL ENGINE</span>
      <span class="meta-chip">🗄️ {html.escape(db_name)}</span>
      <span class="meta-chip">🎛️ {html.escape(filter_summary)}</span>
      {print_btn_html}
    </div>
  </div>

  {kpi_cards_html}

  <div class="bento-grid">
    {''.join(bento_items_html)}
  </div>

<script>
const CHART_CONFIGS = {charts_json};
const PALETTE = {th_palette_json};
const TH_PRIMARY = '{th_primary}';
const TH_SECONDARY = '{th_secondary}';
const TH_BAR_BOTTOM = '{th_bar_bottom}';
const TH_AREA_RGBA = '{th_area_rgba}';
const TH_LINE_RGBA = '{th_line_rgba}';
const TH_GLOW = '{th_glow}';
const TH_TICK = '{tick_color}';
const TH_LEGEND = '{legend_color}';
const TH_GRID = '{grid_line_color}';
const TH_DONUT_BORDER = '{donut_border}';
const TH_TOOLTIP_BG = '{tooltip_bg}';
const TH_IS_LIGHT = {'true' if is_light else 'false'};
const TH_CURRENCY = {json.dumps(curr_sym)};

function fmtValue(val, isCur, isPct, isInt) {{
  if (isCur) return TH_CURRENCY + Number(val).toLocaleString(undefined, {{maximumFractionDigits: 2}});
  if (isPct) return Number(val).toFixed(1) + '%';
  if (isInt) return Math.round(Number(val)).toLocaleString();
  return Number(val).toLocaleString(undefined, {{maximumFractionDigits: 1}});
}}

const shadow3DPlugin = {{
  id: 'shadow3D',
  beforeDatasetsDraw(chart) {{
    const {{ ctx }} = chart;
    ctx.save();
    ctx.shadowColor = TH_GLOW;
    ctx.shadowBlur = 14;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 6;
  }},
  afterDatasetsDraw(chart) {{
    chart.ctx.restore();
  }}
}};

if (typeof Chart !== 'undefined') {{
  Chart.defaults.color = TH_TICK;
  Chart.defaults.font.family = "'Inter', sans-serif";
  Chart.register(shadow3DPlugin);

  const tooltipStyle = {{
    backgroundColor: TH_TOOLTIP_BG,
    titleColor: TH_IS_LIGHT ? '#0F172A' : '#F8FAFC',
    bodyColor: TH_IS_LIGHT ? '#334155' : '#E2E8F0',
    borderColor: TH_PRIMARY,
    borderWidth: 1,
    padding: 10
  }};

  CHART_CONFIGS.forEach((cfg) => {{
    const el = document.getElementById(cfg.id);
    if (!el) return;
    const ctx = el.getContext('2d');

    if (cfg.type === 'pie') {{
      new Chart(ctx, {{
        type: 'doughnut',
        data: {{
          labels: cfg.labels,
          datasets: [{{
            data: cfg.values,
            backgroundColor: PALETTE,
            borderColor: TH_DONUT_BORDER,
            borderWidth: 3,
            hoverOffset: 10
          }}]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          cutout: '66%',
          plugins: {{
            legend: {{
              position: 'right',
              labels: {{ color: TH_LEGEND, boxWidth: 11, padding: 14, font: {{ size: 12, weight: '600' }} }}
            }},
            tooltip: {{
              ...tooltipStyle,
              callbacks: {{
                label: (c) => ` ${{c.label}}: ${{fmtValue(c.raw, cfg.isCurrency, cfg.isPct, cfg.isInt)}}`
              }}
            }}
          }}
        }}
      }});
    }} else if (cfg.type === 'line' || cfg.type === 'area') {{
      const grad = ctx.createLinearGradient(0, 0, 0, 280);
      const strokeColor = cfg.type === 'area' ? TH_SECONDARY : TH_PRIMARY;
      grad.addColorStop(0, cfg.type === 'area' ? TH_AREA_RGBA : TH_LINE_RGBA);
      grad.addColorStop(1, 'rgba(15, 23, 42, 0.0)');

      new Chart(ctx, {{
        type: 'line',
        data: {{
          labels: cfg.labels,
          datasets: [{{
            label: cfg.yLabel,
            data: cfg.values,
            borderColor: strokeColor,
            backgroundColor: grad,
            fill: true,
            tension: 0.36,
            borderWidth: 3,
            pointRadius: 3.5,
            pointHoverRadius: 6,
            pointBackgroundColor: strokeColor,
            pointBorderColor: TH_DONUT_BORDER,
            pointBorderWidth: 2
          }}]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          interaction: {{ mode: 'index', intersect: false }},
          plugins: {{
            legend: {{ display: false }},
            tooltip: {{
              ...tooltipStyle,
              callbacks: {{
                label: (c) => ` ${{cfg.yLabel}}: ${{fmtValue(c.raw, cfg.isCurrency, cfg.isPct, cfg.isInt)}}`
              }}
            }}
          }},
          scales: {{
            x: {{ grid: {{ display: false }}, ticks: {{ maxRotation: 0, autoSkip: true, maxTicksLimit: 10 }} }},
            y: {{
              grid: {{ color: TH_GRID, borderDash: [4, 4] }},
              ticks: {{ callback: (v) => fmtValue(v, cfg.isCurrency, cfg.isPct, cfg.isInt) }}
            }}
          }}
        }}
      }});
    }} else {{
      const barGrad = ctx.createLinearGradient(0, 0, 0, 280);
      barGrad.addColorStop(0, TH_PRIMARY);
      barGrad.addColorStop(0.55, TH_SECONDARY);
      barGrad.addColorStop(1, TH_BAR_BOTTOM);

      new Chart(ctx, {{
        type: 'bar',
        data: {{
          labels: cfg.labels,
          datasets: [{{
            label: cfg.yLabel,
            data: cfg.values,
            backgroundColor: barGrad,
            borderColor: TH_PRIMARY,
            borderWidth: 1,
            borderRadius: 10,
            borderSkipped: false,
            maxBarThickness: 42
          }}]
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {{
            legend: {{ display: false }},
            tooltip: {{
              ...tooltipStyle,
              callbacks: {{
                label: (c) => ` ${{cfg.yLabel}}: ${{fmtValue(c.raw, cfg.isCurrency, cfg.isPct, cfg.isInt)}}`
              }}
            }}
          }},
          scales: {{
            x: {{ grid: {{ display: false }}, ticks: {{ maxRotation: 25 }} }},
            y: {{
              grid: {{ color: TH_GRID, borderDash: [4, 4] }},
              ticks: {{ callback: (v) => fmtValue(v, cfg.isCurrency, cfg.isPct, cfg.isInt) }}
            }}
          }}
        }}
      }});
    }}
  }});
}}
</script>
</body>
</html>
"""
    return full_html, est_height
