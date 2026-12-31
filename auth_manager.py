"""Optional Enterprise Login & Role Gate for Streamlit Deployment.

Security design:
- Passwords are stored ONLY as PBKDF2-SHA256 hashes in Streamlit Secrets
  (`.streamlit/secrets.toml` or Streamlit Cloud -> Settings -> Secrets).
- Zero hardcoded passwords or credentials exist in source code.
- Controlled by `APP_AUTH_ENABLED = true` in Secrets / `.env`.
- Supports roles: `Admin`, `Analyst`, `Viewer`.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any, Dict, Optional

import streamlit as st

from config import APP_AUTH_ENABLED


def hash_password(password: str, iterations: int = 200_000) -> str:
    """Generate a salted PBKDF2-SHA256 hash suitable for `secrets.toml`."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return f"pbkdf2_sha256${iterations}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of a password against a PBKDF2-SHA256 hash."""
    try:
        algo, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def _load_configured_users() -> Dict[str, Dict[str, Any]]:
    """Read `[auth_users.<username>]` entries from Streamlit secrets."""
    users: Dict[str, Dict[str, Any]] = {}
    try:
        if "auth_users" in st.secrets:
            raw = st.secrets["auth_users"]
            for uname, meta in dict(raw).items():
                if isinstance(meta, dict) and meta.get("password_hash"):
                    users[str(uname).strip().lower()] = {
                        "username": str(uname).strip(),
                        "name": str(meta.get("name", uname)),
                        "role": str(meta.get("role", "Analyst")),
                        "password_hash": str(meta["password_hash"]),
                    }
    except Exception:
        pass
    return users


def is_auth_enabled() -> bool:
    """Return True only when APP_AUTH_ENABLED=true AND at least one user exists."""
    return bool(APP_AUTH_ENABLED and _load_configured_users())


def get_current_user() -> Dict[str, str]:
    """Return current authenticated user metadata, or local default user."""
    user = st.session_state.get("auth_user")
    if isinstance(user, dict) and user.get("username"):
        return user
    return {"username": "local_user", "name": "Local Workspace", "role": "Admin"}


def logout() -> None:
    """Clear authenticated session state and rerun."""
    for k in ("auth_user", "auth_authenticated"):
        st.session_state.pop(k, None)
    st.rerun()


def render_login_gate() -> bool:
    """Enforce login screen when auth is enabled.

    Returns True when the user is allowed to access the app, or False after
    rendering the login screen (caller should call `st.stop()`).
    """
    if not is_auth_enabled():
        return True

    if st.session_state.get("auth_authenticated") and st.session_state.get("auth_user"):
        return True

    users = _load_configured_users()
    st.markdown(
        """
        <style>
            .stApp { background: radial-gradient(circle at top right, #1B2942 0%, #0B1220 55%, #070C16 100%) !important; color: #F5F3EF !important; }
            .login-card {
                max-width: 440px;
                margin: 8vh auto 1rem auto;
                background: rgba(16, 24, 39, 0.92);
                border: 1px solid #263449;
                border-top: 4px solid #FF5B55;
                border-radius: 18px;
                padding: 32px 30px 26px 30px;
                box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
            }
        </style>
        <div class="login-card">
            <div style="display:flex; align-items:center; gap:12px; margin-bottom:10px;">
                <div style="width:42px; height:42px; border-radius:12px; background:linear-gradient(135deg,#FF5B55,#63B8FF); display:flex; align-items:center; justify-content:center; font-weight:800; color:#F5F3EF;">AI</div>
                <div>
                    <div style="font-size:1.15rem; font-weight:800; color:#F5F3EF;">Enterprise AI Data Analyst</div>
                    <div style="font-size:0.78rem; color:#8491A5;">Secure Workspace Sign-In</div>
                </div>
            </div>
            <div style="font-size:0.84rem; color:#CBD5E1; margin-top:6px;">
                Authenticate with your workspace credentials to access dashboards, SQL tools, and AI analytics.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid_col, _ = st.columns([1.2, 1.6, 1.2])
    with mid_col:
        with st.form("enterprise_login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="e.g., admin")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
            if submitted:
                rec = users.get(username.strip().lower())
                if rec and verify_password(password, rec["password_hash"]):
                    st.session_state["auth_authenticated"] = True
                    st.session_state["auth_user"] = {
                        "username": rec["username"],
                        "name": rec["name"],
                        "role": rec["role"],
                    }
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
    return False
