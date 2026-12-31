"""Headless Scheduled Business Reports Runner.

Can be executed manually from the UI ("Run Now") or on a recurring cron
schedule via GitHub Actions (`.github/workflows/scheduled_reports.yml`):

    python scheduled_reports.py --run-due
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List

from alerts_manager import dispatch_ad_hoc_alert
from config import (
    ALERT_EMAIL_FROM,
    ALERT_EMAIL_TO,
    SLACK_WEBHOOK_URL,
    SMTP_HOST,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USER,
)
from db_manager import get_active_db_manager
from report_generator import generate_business_report
from workspace_store import list_scheduled_reports, mark_scheduled_report_ran


def run_schedule_job(
    schedule: Dict[str, Any],
    slack_webhook_url: str = "",
    smtp_config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Generate a single scheduled business report and dispatch via Slack/Email."""
    mgr = get_active_db_manager()
    rep_type = schedule.get("report_type", "executive_review")
    report_obj = generate_business_report(
        report_type=rep_type,
        author="Scheduled BI Bot",
    )
    if getattr(report_obj, "status", "success") == "error":
        return {"ok": False, "error": getattr(report_obj, "error", "Report generation failed.")}

    channels = schedule.get("channels") or ["Email"]
    recipients_raw = str(schedule.get("recipients") or "").strip()
    effective_smtp = dict(smtp_config or {})
    if not effective_smtp:
        effective_smtp = {
            "host": SMTP_HOST,
            "port": SMTP_PORT,
            "user": SMTP_USER,
            "password": SMTP_PASSWORD,
            "from_addr": ALERT_EMAIL_FROM or SMTP_USER,
            "to_addr": recipients_raw or ALERT_EMAIL_TO,
        }
    elif recipients_raw:
        effective_smtp["to_addr"] = recipients_raw

    html_bytes = (getattr(report_obj, "html_content", "") or "").encode("utf-8")
    attachments = [(f"Scheduled_{schedule.get('id', 0)}_{rep_type.replace(' ', '_')}.html", html_bytes)] if html_bytes else []

    ev = dispatch_ad_hoc_alert(
        title=f"Scheduled Report: {schedule.get('name', rep_type)}",
        summary=(getattr(report_obj, "executive_summary", "") or "")[:600],
        severity="info",
        metrics={"Report Type": rep_type, "Frequency": schedule.get("frequency", "Weekly")},
        channels=channels,
        slack_webhook_url=slack_webhook_url or SLACK_WEBHOOK_URL,
        smtp_config=effective_smtp,
        dataset_name=mgr.config.custom_name,
        attachments=attachments,
    )
    mark_scheduled_report_ran(int(schedule["id"]))
    return {"ok": True, "status": ev.delivery_status, "detail": ev.detail_message}


def run_all_enabled_schedules() -> List[Dict[str, Any]]:
    """Execute all enabled scheduled report definitions."""
    results = []
    for sched in list_scheduled_reports():
        if not sched.get("enabled"):
            continue
        res = run_schedule_job(sched)
        res["schedule_name"] = sched.get("name")
        results.append(res)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run scheduled BI reports headlessly.")
    parser.add_argument("--run-due", action="store_true", help="Execute all enabled scheduled reports.")
    args = parser.parse_args()
    if args.run_due:
        results = run_all_enabled_schedules()
        print(f"Executed {len(results)} scheduled report job(s).")
        for r in results:
            print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
