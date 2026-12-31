"""Enterprise Alerts & Integrations Manager — Automated Slack & Email Dispatch.

Capabilities:
1. Read-Only SQL Threshold Rules Engine (validated via AST `sqlglot` guardrails).
2. Slack Incoming Webhook integration using rich Slack Block Kit JSON payloads.
3. SMTP Email Alert integration with responsive HTML executive briefing templates.
4. Sandbox Simulation / Dry-Run Preview so clients can test & inspect alerts
   without needing live credentials upfront.
5. Persistent rule & audit history storage in `data/alerts_state.json`.
"""

from __future__ import annotations

import json
import smtplib
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import (
    ALERT_EMAIL_FROM,
    ALERT_EMAIL_TO,
    ALERTS_DB_PATH,
    SLACK_WEBHOOK_URL,
    SMTP_HOST,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USER,
)
from db_manager import DatabaseManager, get_active_db_manager
from sql_validator import validate_sql


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AlertRule:
    """A threshold-based SQL monitoring rule."""
    rule_id: str
    name: str
    description: str
    sql: str
    operator: str  # ">", "<", ">=", "<=", "=="
    threshold: float
    severity: str = "warning"  # "info", "warning", "critical"
    channels: List[str] = field(default_factory=lambda: ["Slack", "Email"])
    enabled: bool = True
    dataset_scope: str = "Default E-Commerce DB"


@dataclass
class AlertDeliveryEvent:
    """Recorded alert evaluation / notification dispatch."""
    event_id: str
    timestamp: str
    rule_name: str
    severity: str
    metric_value: Optional[float]
    threshold_text: str
    triggered: bool
    channels_attempted: List[str]
    delivery_status: str  # "Sent Live", "Simulated (Sandbox)", "Threshold OK", "Error"
    detail_message: str
    slack_payload_preview: Optional[Dict[str, Any]] = None
    email_html_preview: Optional[str] = None


# ---------------------------------------------------------------------------
# Default Rules & Persistence
# ---------------------------------------------------------------------------

DEFAULT_ECOMMERCE_RULES: List[Dict[str, Any]] = [
    {
        "rule_id": "rule_stockout",
        "name": "Zero-Stock Active Products Alert",
        "description": "Triggers when active catalog SKUs have hit 0 units in inventory.",
        "sql": "SELECT COUNT(*) AS metric_value FROM products WHERE is_active = 1 AND stock_quantity = 0",
        "operator": ">",
        "threshold": 0.0,
        "severity": "critical",
        "channels": ["Slack", "Email"],
        "enabled": True,
        "dataset_scope": "Default E-Commerce DB",
    },
    {
        "rule_id": "rule_cancel_rate",
        "name": "Order Cancellation Rate Monitor (%)",
        "description": "Triggers when overall order cancellation rate exceeds 8%.",
        "sql": "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'Cancelled' THEN 1 ELSE 0 END) / COUNT(*), 2) AS metric_value FROM orders",
        "operator": ">",
        "threshold": 8.0,
        "severity": "warning",
        "channels": ["Slack", "Email"],
        "enabled": True,
        "dataset_scope": "Default E-Commerce DB",
    },
    {
        "rule_id": "rule_pending_backlog",
        "name": "Unfulfilled Pending Orders Backlog",
        "description": "Triggers when pending orders exceed 100 orders waiting fulfillment.",
        "sql": "SELECT COUNT(*) AS metric_value FROM orders WHERE status = 'Pending'",
        "operator": ">",
        "threshold": 100.0,
        "severity": "warning",
        "channels": ["Slack"],
        "enabled": True,
        "dataset_scope": "Default E-Commerce DB",
    },
    {
        "rule_id": "rule_low_rating",
        "name": "Low Customer Review Score Watch",
        "description": "Triggers if average product review rating drops below 3.5 stars.",
        "sql": "SELECT ROUND(AVG(rating), 2) AS metric_value FROM reviews",
        "operator": "<",
        "threshold": 3.5,
        "severity": "info",
        "channels": ["Email"],
        "enabled": True,
        "dataset_scope": "Default E-Commerce DB",
    },
]


def _load_state() -> Dict[str, Any]:
    """Load persisted alert rules and history."""
    if ALERTS_DB_PATH.exists():
        try:
            data = json.loads(ALERTS_DB_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "rules" in data:
                return data
        except Exception:
            pass
    return {
        "rules": DEFAULT_ECOMMERCE_RULES.copy(),
        "history": [],
    }


def _save_state(state: Dict[str, Any]) -> None:
    """Persist alert rules and history to disk."""
    ALERTS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Keep latest 100 history records
    state["history"] = state.get("history", [])[:100]
    ALERTS_DB_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def list_alert_rules() -> List[AlertRule]:
    """Return all configured alert rules."""
    state = _load_state()
    return [AlertRule(**r) for r in state.get("rules", [])]


def save_alert_rule(rule: AlertRule) -> None:
    """Add or update an alert rule."""
    state = _load_state()
    rules = state.get("rules", [])
    updated = False
    for idx, r in enumerate(rules):
        if r.get("rule_id") == rule.rule_id:
            rules[idx] = asdict(rule)
            updated = True
            break
    if not updated:
        rules.append(asdict(rule))
    state["rules"] = rules
    _save_state(state)


def delete_alert_rule(rule_id: str) -> None:
    """Delete an alert rule by ID."""
    state = _load_state()
    state["rules"] = [r for r in state.get("rules", []) if r.get("rule_id") != rule_id]
    _save_state(state)


def get_alert_history() -> List[AlertDeliveryEvent]:
    """Return past alert evaluation & delivery events."""
    state = _load_state()
    events = []
    for item in state.get("history", []):
        try:
            events.append(AlertDeliveryEvent(**item))
        except Exception:
            pass
    return events


def clear_alert_history() -> None:
    """Clear audit history log."""
    state = _load_state()
    state["history"] = []
    _save_state(state)


def _append_history(event: AlertDeliveryEvent) -> None:
    state = _load_state()
    history = state.get("history", [])
    history.insert(0, asdict(event))
    state["history"] = history[:100]
    _save_state(state)


# ---------------------------------------------------------------------------
# Payload Builders (Slack Block Kit & Executive HTML Email)
# ---------------------------------------------------------------------------

def build_slack_payload(
    title: str,
    summary: str,
    severity: str = "warning",
    metrics: Optional[Dict[str, str]] = None,
    dataset_name: str = "Enterprise Analytics DB",
    sql_snippet: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct an executive Slack Block Kit notification payload."""
    sev_map = {
        "critical": ("🔴 CRITICAL ALERT", "#EF4444"),
        "warning": ("🟠 KPI WARNING", "#F59E0B"),
        "info": ("🔵 EXECUTIVE BRIEFING", "#38BDF8"),
    }
    sev_label, color_hex = sev_map.get(severity.lower(), ("🔔 ANALYTICS ALERT", "#6366F1"))
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    blocks: List[Dict[str, Any]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": f"{sev_label}: {title}"[:150], "emoji": True},
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": summary[:2800]},
        },
    ]

    if metrics:
        fields = [
            {"type": "mrkdwn", "text": f"*{k}:*\n`{v}`"}
            for k, v in list(metrics.items())[:8]
        ]
        blocks.append({"type": "section", "fields": fields})

    if sql_snippet:
        blocks.append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Verified Read-Only SQL:*\n```{sql_snippet[:600]}```"},
        })

    blocks.append({
        "type": "context",
        "elements": [
            {"type": "mrkdwn", "text": f"🗄️ *Dataset:* {dataset_name}  |  🕒 *Timestamp:* {ts_str}  |  🛡️ *AST Guardrail Verified*"}
        ],
    })

    return {
        "text": f"{sev_label}: {title}",
        "attachments": [{"color": color_hex, "blocks": blocks}],
    }


def build_email_html(
    title: str,
    summary: str,
    severity: str = "warning",
    metrics: Optional[Dict[str, str]] = None,
    dataset_name: str = "Enterprise Analytics DB",
    sql_snippet: Optional[str] = None,
) -> str:
    """Build a polished responsive corporate HTML email alert."""
    sev_colors = {
        "critical": ("#EF4444", "CRITICAL ALERT"),
        "warning": ("#F59E0B", "KPI WARNING"),
        "info": ("#38BDF8", "EXECUTIVE BRIEFING"),
    }
    accent, badge_text = sev_colors.get(severity.lower(), ("#6366F1", "ANALYTICS ALERT"))
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    metrics_html = ""
    if metrics:
        rows = "".join([
            f"<tr><td style='padding:8px 12px;border-bottom:1px solid #334155;color:#94A3B8;font-weight:600;'>{k}</td>"
            f"<td style='padding:8px 12px;border-bottom:1px solid #334155;color:#F8FAFC;font-weight:700;text-align:right;'>{v}</td></tr>"
            for k, v in metrics.items()
        ])
        metrics_html = f"""
        <table style="width:100%;border-collapse:collapse;background:#1E293B;border-radius:8px;margin:16px 0;">
            {rows}
        </table>
        """

    sql_html = ""
    if sql_snippet:
        sql_html = f"""
        <div style="margin-top:16px;">
            <div style="font-size:12px;color:#94A3B8;margin-bottom:4px;text-transform:uppercase;">Verified Read-Only SQL</div>
            <pre style="background:#020617;color:#38BDF8;padding:12px;border-radius:8px;font-size:12px;overflow-x:auto;border:1px solid #1E293B;">{sql_snippet}</pre>
        </div>
        """

    return f"""
    <div style="font-family:'Segoe UI',Arial,sans-serif;background:#0B1120;color:#F8FAFC;padding:24px;border-radius:12px;border:1px solid #1E293B;max-width:680px;">
        <div style="display:inline-block;background:{accent}22;color:{accent};border:1px solid {accent};padding:4px 12px;border-radius:20px;font-size:11px;font-weight:700;letter-spacing:0.06em;">
            {badge_text}
        </div>
        <h2 style="margin:12px 0 6px 0;color:#F8FAFC;font-size:20px;">{title}</h2>
        <div style="color:#94A3B8;font-size:12px;margin-bottom:16px;">
            Source: <strong style="color:#CBD5E1;">{dataset_name}</strong> · Generated: {ts_str}
        </div>
        <div style="background:#111827;border-left:4px solid {accent};padding:14px 16px;border-radius:6px;color:#E2E8F0;line-height:1.55;font-size:14px;">
            {summary}
        </div>
        {metrics_html}
        {sql_html}
        <div style="margin-top:20px;padding-top:12px;border-top:1px solid #1E293B;font-size:11px;color:#64748B;">
            Sent automatically by Enterprise AI Data Analyst & BI Suite · Read-Only AST Guardrail Protected
        </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Live Dispatchers (Slack Webhook & SMTP Email)
# ---------------------------------------------------------------------------

def send_slack_notification(
    payload: Dict[str, Any],
    webhook_url: Optional[str] = None,
) -> Tuple[bool, str]:
    """Send a Slack Block Kit payload via Incoming Webhook."""
    url = (webhook_url or SLACK_WEBHOOK_URL or "").strip()
    if not url:
        return False, "No Slack Webhook URL configured (running in Sandbox preview mode)."
    if not url.startswith("https://hooks.slack.com/"):
        return False, "Invalid Slack Webhook URL format (expected https://hooks.slack.com/...)."

    try:
        resp = requests.post(url, json=payload, timeout=10)
        if 200 <= resp.status_code < 300:
            return True, "Delivered live to Slack channel."
        return False, f"Slack HTTP {resp.status_code}: {resp.text[:150]}"
    except Exception as exc:
        return False, f"Slack network error: {exc}"


def send_email_notification(
    subject: str,
    html_body: str,
    text_body: str,
    smtp_host: Optional[str] = None,
    smtp_port: Optional[int] = None,
    smtp_user: Optional[str] = None,
    smtp_password: Optional[str] = None,
    sender: Optional[str] = None,
    recipients: Optional[str] = None,
    attachments: Optional[List[Tuple[str, bytes]]] = None,
) -> Tuple[bool, str]:
    """Send an HTML + plain-text executive alert via SMTP, with optional file attachments."""
    host = (smtp_host or SMTP_HOST or "").strip()
    port = int(smtp_port or SMTP_PORT or 587)
    user = (smtp_user or SMTP_USER or "").strip()
    pwd = (smtp_password or SMTP_PASSWORD or "").strip()
    from_addr = (sender or ALERT_EMAIL_FROM or user).strip()
    to_raw = (recipients or ALERT_EMAIL_TO or "").strip()

    if not (host and user and pwd and to_raw):
        return False, "SMTP credentials or recipient missing (running in Sandbox preview mode)."

    to_list = [e.strip() for e in to_raw.split(",") if e.strip()]
    if not to_list:
        return False, "No valid recipient email addresses provided."

    alt_part = MIMEMultipart("alternative")
    alt_part.attach(MIMEText(text_body, "plain", "utf-8"))
    alt_part.attach(MIMEText(html_body, "html", "utf-8"))

    if attachments:
        msg = MIMEMultipart("mixed")
        msg.attach(alt_part)
        for fname, data_bytes in attachments:
            part = MIMEApplication(data_bytes, Name=fname)
            part["Content-Disposition"] = f'attachment; filename="{fname}"'
            msg.attach(part)
    else:
        msg = alt_part

    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = ", ".join(to_list)

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=12) as server:
                server.login(user, pwd)
                server.sendmail(from_addr, to_list, msg.as_string())
        else:
            with smtplib.SMTP(host, port, timeout=12) as server:
                server.ehlo()
                server.starttls()
                server.login(user, pwd)
                server.sendmail(from_addr, to_list, msg.as_string())
        return True, f"Email delivered live to {len(to_list)} recipient(s)."
    except Exception as exc:
        return False, f"SMTP delivery error: {exc}"


# ---------------------------------------------------------------------------
# Rule Evaluation & Dispatch Orchestrator
# ---------------------------------------------------------------------------

def _check_threshold(value: float, operator: str, threshold: float) -> bool:
    if operator == ">":
        return value > threshold
    if operator == "<":
        return value < threshold
    if operator == ">=":
        return value >= threshold
    if operator == "<=":
        return value <= threshold
    if operator == "==":
        return abs(value - threshold) < 1e-6
    return False


def evaluate_and_dispatch_rules(
    db_manager: Optional[DatabaseManager] = None,
    slack_webhook_url: str = "",
    smtp_config: Optional[Dict[str, Any]] = None,
    force_test_dispatch: bool = False,
) -> List[AlertDeliveryEvent]:
    """Evaluate all enabled SQL alert rules safely and dispatch Slack/Email alerts on breach."""
    mgr = db_manager or get_active_db_manager()
    rules = [r for r in list_alert_rules() if r.enabled]
    events: List[AlertDeliveryEvent] = []
    smtp_cfg = smtp_config or {}

    for rule in rules:
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        threshold_desc = f"Value {rule.operator} {rule.threshold}"

        # Validate SQL with AST guardrails first
        val_res = validate_sql(rule.sql, dialect=mgr.dialect)
        if not val_res.is_valid:
            ev = AlertDeliveryEvent(
                event_id=str(uuid.uuid4())[:8],
                timestamp=ts_str,
                rule_name=rule.name,
                severity=rule.severity,
                metric_value=None,
                threshold_text=threshold_desc,
                triggered=False,
                channels_attempted=rule.channels,
                delivery_status="Error",
                detail_message=f"AST Guardrail Rejected SQL: {val_res.message}",
            )
            _append_history(ev)
            events.append(ev)
            continue

        try:
            df, _ = mgr.execute_query(val_res.sql)
            if df.empty:
                raise ValueError("Query returned 0 rows.")
            metric_val = float(df.iloc[0, 0])
        except Exception as exc:
            ev = AlertDeliveryEvent(
                event_id=str(uuid.uuid4())[:8],
                timestamp=ts_str,
                rule_name=rule.name,
                severity=rule.severity,
                metric_value=None,
                threshold_text=threshold_desc,
                triggered=False,
                channels_attempted=rule.channels,
                delivery_status="Error",
                detail_message=f"Execution skipped/failed on `{mgr.config.custom_name}`: {exc}",
            )
            _append_history(ev)
            events.append(ev)
            continue

        triggered = _check_threshold(metric_val, rule.operator, rule.threshold) or force_test_dispatch

        if not triggered:
            ev = AlertDeliveryEvent(
                event_id=str(uuid.uuid4())[:8],
                timestamp=ts_str,
                rule_name=rule.name,
                severity=rule.severity,
                metric_value=round(metric_val, 2),
                threshold_text=threshold_desc,
                triggered=False,
                channels_attempted=[],
                delivery_status="Threshold OK",
                detail_message=f"Measured `{metric_val:,.2f}` (within safe bounds; threshold {threshold_desc} not breached).",
            )
            _append_history(ev)
            events.append(ev)
            continue

        # Threshold breached -> build payloads and send!
        metrics_dict = {
            "Measured Value": f"{metric_val:,.2f}",
            "Alert Threshold": threshold_desc,
            "Database": mgr.config.custom_name,
            "Severity": rule.severity.upper(),
        }
        slack_payload = build_slack_payload(
            title=rule.name,
            summary=f"{rule.description}\n• Current Value: *{metric_val:,.2f}* (Rule: `{threshold_desc}`)",
            severity=rule.severity,
            metrics=metrics_dict,
            dataset_name=mgr.config.custom_name,
            sql_snippet=val_res.sql,
        )
        email_html = build_email_html(
            title=rule.name,
            summary=f"{rule.description}<br><br>Measured Value: <strong>{metric_val:,.2f}</strong> (Rule: <code>{threshold_desc}</code>)",
            severity=rule.severity,
            metrics=metrics_dict,
            dataset_name=mgr.config.custom_name,
            sql_snippet=val_res.sql,
        )

        delivery_notes: List[str] = []
        any_live = False

        if "Slack" in rule.channels:
            ok_s, msg_s = send_slack_notification(slack_payload, webhook_url=slack_webhook_url)
            any_live = any_live or ok_s
            delivery_notes.append(f"Slack: {msg_s}")

        if "Email" in rule.channels:
            ok_e, msg_e = send_email_notification(
                subject=f"[{rule.severity.upper()}] {rule.name} — {mgr.config.custom_name}",
                html_body=email_html,
                text_body=f"{rule.name}: Measured {metric_val:,.2f} (Rule: {threshold_desc})",
                smtp_host=smtp_cfg.get("host"),
                smtp_port=smtp_cfg.get("port"),
                smtp_user=smtp_cfg.get("user"),
                smtp_password=smtp_cfg.get("password"),
                sender=smtp_cfg.get("sender"),
                recipients=smtp_cfg.get("recipients"),
            )
            any_live = any_live or ok_e
            delivery_notes.append(f"Email: {msg_e}")

        status_label = "Sent Live" if any_live else "Simulated (Sandbox)"
        ev = AlertDeliveryEvent(
            event_id=str(uuid.uuid4())[:8],
            timestamp=ts_str,
            rule_name=rule.name,
            severity=rule.severity,
            metric_value=round(metric_val, 2),
            threshold_text=threshold_desc,
            triggered=True,
            channels_attempted=rule.channels,
            delivery_status=status_label,
            detail_message=" | ".join(delivery_notes),
            slack_payload_preview=slack_payload,
            email_html_preview=email_html,
        )
        _append_history(ev)
        events.append(ev)

    return events


def dispatch_ad_hoc_alert(
    title: str,
    summary: str,
    severity: str = "info",
    metrics: Optional[Dict[str, str]] = None,
    sql_snippet: Optional[str] = None,
    channels: Optional[List[str]] = None,
    slack_webhook_url: str = "",
    smtp_config: Optional[Dict[str, Any]] = None,
    dataset_name: str = "Active Dataset",
    attachments: Optional[List[Tuple[str, bytes]]] = None,
) -> AlertDeliveryEvent:
    """Dispatch an executive insight, RCA finding, or forecast straight to Slack / Email."""
    chosen_channels = channels or ["Slack", "Email"]
    smtp_cfg = smtp_config or {}
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    slack_payload = build_slack_payload(
        title=title,
        summary=summary,
        severity=severity,
        metrics=metrics,
        dataset_name=dataset_name,
        sql_snippet=sql_snippet,
    )
    email_html = build_email_html(
        title=title,
        summary=summary,
        severity=severity,
        metrics=metrics,
        dataset_name=dataset_name,
        sql_snippet=sql_snippet,
    )

    notes: List[str] = []
    any_live = False

    if "Slack" in chosen_channels:
        ok_s, msg_s = send_slack_notification(slack_payload, webhook_url=slack_webhook_url)
        any_live = any_live or ok_s
        notes.append(f"Slack: {msg_s}")

    if "Email" in chosen_channels:
        ok_e, msg_e = send_email_notification(
            subject=f"[{severity.upper()}] {title} — {dataset_name}",
            html_body=email_html,
            text_body=f"{title}\n\n{summary}",
            smtp_host=smtp_cfg.get("host"),
            smtp_port=smtp_cfg.get("port"),
            smtp_user=smtp_cfg.get("user"),
            smtp_password=smtp_cfg.get("password"),
            sender=smtp_cfg.get("sender"),
            recipients=smtp_cfg.get("recipients"),
            attachments=attachments,
        )
        any_live = any_live or ok_e
        notes.append(f"Email: {msg_e}")

    ev = AlertDeliveryEvent(
        event_id=str(uuid.uuid4())[:8],
        timestamp=ts_str,
        rule_name=title,
        severity=severity,
        metric_value=None,
        threshold_text="Ad-Hoc Executive Dispatch",
        triggered=True,
        channels_attempted=chosen_channels,
        delivery_status="Sent Live" if any_live else "Simulated (Sandbox)",
        detail_message=" | ".join(notes),
        slack_payload_preview=slack_payload,
        email_html_preview=email_html,
    )
    _append_history(ev)
    return ev
