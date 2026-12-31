"""Central configuration for the AI Data Analyst Agent.

All sensitive credentials (LLM API keys, Slack webhooks, SMTP secrets, and
optional authentication settings) are loaded exclusively on the backend from
Streamlit Secrets (`st.secrets`) or environment variables / `.env`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).parent
DATABASE_PATH = PROJECT_DIR / "data" / "ecommerce.db"
ALERTS_DB_PATH = PROJECT_DIR / "data" / "alerts_state.json"
ACTIVE_DB_STATE_PATH = PROJECT_DIR / "data" / "active_connection.json"
UPLOADS_DIR = PROJECT_DIR / "data" / "uploads"
WORKSPACE_DB_PATH = PROJECT_DIR / "data" / "app_audit.db"

# Load backend secrets from .env if present (local development)
load_dotenv(PROJECT_DIR / ".env")


def _get_secret(key: str, default: Any = "") -> Any:
    """Resolve configuration value from env vars, `.env`, or Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val is not None and str(env_val).strip() != "":
        return env_val
    try:
        import streamlit as st
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return default


# ---------------------------------------------------------------------------
# LLM Configuration (Backend-Only — Never Hardcode Keys!)
# ---------------------------------------------------------------------------
GOOGLE_API_KEY = str(_get_secret("GOOGLE_API_KEY", ""))
MODEL_NAME = str(_get_secret("MODEL_NAME", "gemini-3.1-flash-lite-preview"))
FALLBACK_MODELS = ["gemini-3.1-flash-lite-preview", "gemini-3-flash-preview", "gemini-3.8-flash"]

# ---------------------------------------------------------------------------
# Automated Alerts Integration Configuration (Backend Defaults)
# ---------------------------------------------------------------------------
SLACK_WEBHOOK_URL = str(_get_secret("SLACK_WEBHOOK_URL", ""))
SMTP_HOST = str(_get_secret("SMTP_HOST", "smtp.gmail.com"))
SMTP_PORT = int(_get_secret("SMTP_PORT", "587") or 587)
SMTP_USER = str(_get_secret("SMTP_USER", ""))
SMTP_PASSWORD = str(_get_secret("SMTP_PASSWORD", ""))
ALERT_EMAIL_FROM = str(_get_secret("ALERT_EMAIL_FROM", ""))
ALERT_EMAIL_TO = str(_get_secret("ALERT_EMAIL_TO", ""))

# ---------------------------------------------------------------------------
# SQL Guardrails & Agent Execution Limits
# ---------------------------------------------------------------------------
DEFAULT_ROW_LIMIT = int(_get_secret("DEFAULT_ROW_LIMIT", "100") or 100)
MAX_ROW_LIMIT = int(_get_secret("MAX_ROW_LIMIT", "1000") or 1000)
MAX_CORRECTION_ATTEMPTS = int(_get_secret("MAX_CORRECTION_ATTEMPTS", "2") or 2)
ALLOWED_SQL_TYPES = {"SELECT"}

# ---------------------------------------------------------------------------
# Optional Authentication Gate Settings
# ---------------------------------------------------------------------------
APP_AUTH_ENABLED = str(_get_secret("APP_AUTH_ENABLED", "false")).strip().lower() in ("1", "true", "yes", "on")
