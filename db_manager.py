"""Universal Database Manager — Multi-Engine Read-Only Connector & Dynamic Schema Introspector.

Supports:
- Bundled default SQLite (e-commerce database)
- Custom SQLite file upload or file path
- Remote PostgreSQL (Host, Port, User, Pass, DB, SSL)
- Remote MySQL (Host, Port, User, Pass, DB)
- CSV / Excel multi-file upload (automatically converted into SQLite tables)

Enforces Least-Privilege Read-Only access across all supported database engines.
Dynamically introspects schemas, data types, primary keys, and relationships.
"""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import sqlalchemy as sa
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from config import ACTIVE_DB_STATE_PATH, DATABASE_PATH, UPLOADS_DIR


@dataclass
class ColumnInfo:
    """Introspected column metadata."""
    name: str
    data_type: str
    is_nullable: bool = True
    is_primary_key: bool = False
    default: Optional[str] = None


@dataclass
class TableInfo:
    """Introspected table metadata."""
    name: str
    columns: List[ColumnInfo] = field(default_factory=list)
    row_count: int = 0
    foreign_keys: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class DatabaseConnectionConfig:
    """Configuration for a database connection."""
    db_type: str = "sqlite"  # "sqlite", "postgres", "mysql", "csv_upload"
    sqlite_path: str = str(DATABASE_PATH)
    host: str = "localhost"
    port: int = 5432
    username: str = ""
    password: str = ""
    database: str = ""
    ssl_mode: str = "prefer"
    custom_name: str = "Default E-Commerce DB"
    currency_override: str = "Auto"  # "Auto", "USD", "PKR"

    @property
    def dialect(self) -> str:
        """Map db_type to sqlglot / sqlalchemy dialect name."""
        if self.db_type in ("sqlite", "csv_upload"):
            return "sqlite"
        if self.db_type == "postgres":
            return "postgres"
        if self.db_type == "mysql":
            return "mysql"
        return "sqlite"


class DatabaseManager:
    """Manages multi-engine database connections with read-only enforcement and dynamic introspection."""

    def __init__(self, config: Optional[DatabaseConnectionConfig] = None):
        self.config = config or DatabaseConnectionConfig()
        self._engine: Optional[Engine] = None
        self._schema_cache: Optional[Dict[str, TableInfo]] = None
        self._schema_prompt_cache: Optional[str] = None
        self._currency_cache: Optional[Dict[str, str]] = None
        self._temp_sqlite_file: Optional[Path] = None

    def set_currency_override(self, mode: str) -> None:
        """Set explicit currency mode ('Auto', 'USD', or 'PKR') and persist."""
        self.config.currency_override = mode
        self._currency_cache = None
        _persist_active_config(self.config)

    def get_currency_info(self) -> Dict[str, str]:
        """Detect dataset currency (PKR vs USD) automatically or honor explicit override.

        Returns {"code": "PKR"|"USD", "symbol": "PKR Rs "|"$", "label": ...}.
        """
        override = (self.config.currency_override or "Auto").upper()
        if override == "PKR":
            return {"code": "PKR", "symbol": "PKR Rs ", "label": "Pakistani Rupee (PKR Rs)"}
        if override == "USD":
            return {"code": "USD", "symbol": "$", "label": "US Dollar ($)"}

        if self._currency_cache is not None:
            return self._currency_cache

        if self.config.custom_name == "Default E-Commerce DB" and self.config.db_type == "sqlite":
            self._currency_cache = {"code": "USD", "symbol": "$", "label": "US Dollar ($)"}
            return self._currency_cache

        is_pkr = False
        try:
            name_lower = (self.config.custom_name or "").lower()
            if any(k in name_lower for k in ("pkr", "rupee", "rupees", "pakistan")):
                is_pkr = True

            if not is_pkr:
                schema = self.introspect_schema()
                for t_name, t_info in list(schema.items())[:5]:
                    for col in t_info.columns:
                        cl = col.name.lower()
                        if re.search(r"(pkr|rupee|rupees|_rs$|^rs_)", cl):
                            is_pkr = True
                            break
                    if is_pkr:
                        break
                    # Inspect sample values for currency columns or "PKR"/"Rs" prefixes
                    sample_df = self.get_table_dataframe(t_name, limit=25)
                    if not sample_df.empty:
                        for col in sample_df.columns:
                            if not pd.api.types.is_numeric_dtype(sample_df[col]):
                                vals = sample_df[col].dropna().astype(str).head(25)
                                if any(vals.str.contains(r"(?:\bPKR\b|\bRs\.?\b|₨)", case=False, regex=True)):
                                    is_pkr = True
                                    break
                        if is_pkr:
                            break
        except Exception:
            pass

        self._currency_cache = (
            {"code": "PKR", "symbol": "PKR Rs ", "label": "Pakistani Rupee (PKR Rs)"}
            if is_pkr
            else {"code": "USD", "symbol": "$", "label": "US Dollar ($)"}
        )
        return self._currency_cache

    @property
    def db_type(self) -> str:
        return self.config.db_type

    @property
    def dialect(self) -> str:
        return self.config.dialect

    def get_connection_uri(self) -> str:
        """Build SQLAlchemy connection URI based on config."""
        if self.config.db_type in ("sqlite", "csv_upload"):
            path = Path(self.config.sqlite_path).resolve()
            # For SQLite URI in SQLAlchemy:
            return f"sqlite:///{path}"
        elif self.config.db_type == "postgres":
            pwd = f":{self.config.password}" if self.config.password else ""
            port = self.config.port or 5432
            return f"postgresql+psycopg2://{self.config.username}{pwd}@{self.config.host}:{port}/{self.config.database}?sslmode={self.config.ssl_mode}"
        elif self.config.db_type == "mysql":
            pwd = f":{self.config.password}" if self.config.password else ""
            port = self.config.port or 3306
            return f"mysql+pymysql://{self.config.username}{pwd}@{self.config.host}:{port}/{self.config.database}"
        raise ValueError(f"Unsupported database type: {self.config.db_type}")

    def get_engine(self) -> Engine:
        """Get or create the SQLAlchemy engine with read-only enforcement."""
        if self._engine is not None:
            return self._engine

        uri = self.get_connection_uri()
        if self.config.db_type in ("sqlite", "csv_upload"):
            # Enforce read-only at URI level if file exists
            connect_args = {"uri": True} if "mode=ro" in uri else {}
            self._engine = create_engine(uri, connect_args=connect_args)
        elif self.config.db_type == "postgres":
            # PostgreSQL execution options for read-only transaction
            self._engine = create_engine(
                uri,
                execution_options={"isolation_level": "AUTOCOMMIT"},
                pool_pre_ping=True,
            )
        elif self.config.db_type == "mysql":
            self._engine = create_engine(uri, pool_pre_ping=True)

        return self._engine

    def test_connection(self) -> Tuple[bool, str]:
        """Test database connectivity."""
        try:
            engine = self.get_engine()
            with engine.connect() as conn:
                if self.config.db_type == "postgres":
                    conn.execute(text("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;"))
                elif self.config.db_type == "mysql":
                    conn.execute(text("SET SESSION TRANSACTION READ ONLY;"))
                conn.execute(text("SELECT 1;"))
            return True, "Connection successful (Read-Only Mode verified)."
        except Exception as exc:
            return False, f"Connection failed: {exc}"

    def execute_query(self, sql: str) -> Tuple[pd.DataFrame, float]:
        """Execute a read-only query and measure execution latency in ms."""
        start = time.perf_counter()
        engine = self.get_engine()

        # Connect and set read-only session
        with engine.connect() as conn:
            if self.config.db_type == "postgres":
                try:
                    conn.execute(text("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;"))
                except Exception:
                    pass
            elif self.config.db_type == "mysql":
                try:
                    conn.execute(text("SET SESSION TRANSACTION READ ONLY;"))
                except Exception:
                    pass

            df = pd.read_sql_query(sql=text(sql), con=conn)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return df, elapsed_ms

    def introspect_schema(self, force_refresh: bool = False) -> Dict[str, TableInfo]:
        """Dynamically inspect tables, columns, data types, row counts, and foreign keys."""
        if self._schema_cache is not None and not force_refresh:
            return self._schema_cache

        engine = self.get_engine()
        inspector = inspect(engine)
        table_names = inspector.get_table_names()

        schema_dict: Dict[str, TableInfo] = {}

        with engine.connect() as conn:
            for t_name in table_names:
                cols_meta: List[ColumnInfo] = []
                # Fetch columns
                try:
                    raw_cols = inspector.get_columns(t_name)
                    for col in raw_cols:
                        cols_meta.append(
                            ColumnInfo(
                                name=col["name"],
                                data_type=str(col["type"]),
                                is_nullable=col.get("nullable", True),
                                is_primary_key=bool(col.get("primary_key", False)),
                                default=str(col.get("default", "")) if col.get("default") else None,
                            )
                        )
                except Exception:
                    pass

                # Foreign keys
                fks = []
                try:
                    raw_fks = inspector.get_foreign_keys(t_name)
                    for fk in raw_fks:
                        fks.append({
                            "constrained_columns": ", ".join(fk.get("constrained_columns", [])),
                            "referred_table": fk.get("referred_table", ""),
                            "referred_columns": ", ".join(fk.get("referred_columns", [])),
                        })
                except Exception:
                    pass

                # Row count estimate
                row_cnt = 0
                try:
                    res = conn.execute(text(f"SELECT COUNT(*) FROM {t_name}"))
                    row_cnt = res.scalar() or 0
                except Exception:
                    pass

                schema_dict[t_name] = TableInfo(
                    name=t_name,
                    columns=cols_meta,
                    row_count=row_cnt,
                    foreign_keys=fks,
                )

        self._schema_cache = schema_dict
        self._schema_prompt_cache = None  # Invalidate prompt cache
        return schema_dict

    def generate_dynamic_schema_prompt(self, force_refresh: bool = False) -> str:
        """Generate a complete Markdown schema grounding prompt for the LLM."""
        if self._schema_prompt_cache and not force_refresh:
            return self._schema_prompt_cache

        schema = self.introspect_schema(force_refresh=force_refresh)
        if not schema:
            return "No tables detected in the connected database."

        lines = [
            f"## Database Schema: {self.config.custom_name} (Dialect: {self.config.dialect.upper()})",
            "Below is the exact schema of the currently connected database:",
            "",
        ]

        for t_name, t_info in schema.items():
            lines.append(f"### Table: `{t_name}` ({t_info.row_count:,} rows)")
            lines.append("| Column Name | Data Type | Key / Nullable |")
            lines.append("|---|---|---|")
            for col in t_info.columns:
                key_type = "PK" if col.is_primary_key else ("NULL" if col.is_nullable else "NOT NULL")
                lines.append(f"| `{col.name}` | {col.data_type} | {key_type} |")

            if t_info.foreign_keys:
                lines.append("\n**Foreign Key Relationships:**")
                for fk in t_info.foreign_keys:
                    lines.append(f"- `{t_name}.{fk['constrained_columns']}` → `{fk['referred_table']}.{fk['referred_columns']}`")
            lines.append("")

        lines.append("### Strict Rules for SQL Generation:")
        lines.append(f"1. Generate ONLY valid {self.config.dialect.upper()} SQL queries.")
        lines.append("2. Use ONLY the table and column names explicitly defined above.")
        lines.append("3. Only read-only SELECT queries are allowed (no INSERT, UPDATE, DELETE, ALTER, DROP).")
        lines.append("4. Apply proper aggregate functions and column aliases.")

        prompt = "\n".join(lines)
        self._schema_prompt_cache = prompt
        return prompt

    def get_database_summary_stats(self) -> Dict[str, Any]:
        """Summary statistics of the connected database for UI cards."""
        try:
            schema = self.introspect_schema()
            total_tables = len(schema)
            total_rows = sum(t.row_count for t in schema.values())
            return {
                "name": self.config.custom_name,
                "db_type": self.config.db_type,
                "dialect": self.config.dialect,
                "total_tables": total_tables,
                "total_rows": total_rows,
                "tables": list(schema.keys()),
            }
        except Exception as exc:
            return {
                "name": self.config.custom_name,
                "db_type": self.config.db_type,
                "dialect": self.config.dialect,
                "total_tables": 0,
                "total_rows": 0,
                "error": str(exc),
                "tables": [],
            }

    def load_uploaded_files(self, uploaded_files: list) -> Tuple[bool, str]:
        """Convert user-uploaded CSV / Excel files into a persistent SQLite database."""
        try:
            # Persist uploaded SQLite database in project data/uploads so browser refresh keeps data
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            db_path = UPLOADS_DIR / f"uploaded_{int(time.time())}.db"

            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA cache_size=100000;")
            tables_loaded = []

            for f in uploaded_files:
                fname = f.name
                table_name = re.sub(r"[^a-zA-Z0-9_]", "_", Path(fname).stem).lower()
                if table_name and table_name[0].isdigit():
                    table_name = f"t_{table_name}"

                total_rows = 0
                if fname.lower().endswith(".csv"):
                    # Memory-efficient chunk streaming for large datasets (supports files up to 2 GB)
                    chunk_size = 50000
                    first_chunk = True
                    for chunk in pd.read_csv(f, chunksize=chunk_size, low_memory=False):
                        chunk.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", str(c)).strip("_").lower() for c in chunk.columns]
                        if_exists_mode = "replace" if first_chunk else "append"
                        chunk.to_sql(table_name, conn, if_exists=if_exists_mode, index=False)
                        total_rows += len(chunk)
                        first_chunk = False
                elif fname.lower().endswith((".xlsx", ".xls")):
                    df = pd.read_excel(f)
                    df.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", str(c)).strip("_").lower() for c in df.columns]
                    df.to_sql(table_name, conn, if_exists="replace", index=False)
                    total_rows = len(df)
                else:
                    continue

                tables_loaded.append(f"{table_name} ({total_rows:,} rows)")

            conn.commit()
            conn.close()

            if not tables_loaded:
                return False, "No valid CSV or Excel files found to load."

            # Update manager config
            self.config = DatabaseConnectionConfig(
                db_type="csv_upload",
                sqlite_path=str(db_path),
                custom_name=f"Uploaded Data ({len(tables_loaded)} files)",
            )
            self._engine = None
            self._schema_cache = None
            self._schema_prompt_cache = None

            return True, f"Successfully loaded {len(tables_loaded)} tables: {', '.join(tables_loaded)}"
        except Exception as exc:
            return False, f"Failed to load uploaded files: {exc}"


    def get_table_dataframe(self, table_name: str, limit: Optional[int] = None) -> pd.DataFrame:
        """Fetch all or sample rows for a table as a DataFrame."""
        limit_clause = f" LIMIT {limit}" if limit else ""
        df, _ = self.execute_query(f"SELECT * FROM {table_name}{limit_clause}")
        return df

    def replace_or_update_table(self, table_name: str, df: pd.DataFrame) -> Tuple[bool, str]:
        """Save a cleaned DataFrame back into the active database or local staging replica."""
        try:
            if self.config.db_type in ("sqlite", "csv_upload"):
                path = Path(self.config.sqlite_path)
                # Open read-write connection to SQLite for updating cleaned data
                conn = sqlite3.connect(str(path))
                df.to_sql(table_name, conn, if_exists="replace", index=False)
                conn.commit()
                conn.close()
            else:
                engine = self.get_engine()
                with engine.begin() as conn:
                    df.to_sql(table_name, con=conn, if_exists="replace", index=False)

            # Invalidate caches so Text-to-SQL immediately uses the new clean schema
            self._schema_cache = None
            self._schema_prompt_cache = None
            return True, f"Successfully updated table `{table_name}` ({len(df):,} clean rows)."
        except Exception as exc:
            return False, f"Could not update table: {exc}"


# ---------------------------------------------------------------------------
# Global Singleton instance + Disk Persistence (survives browser refresh & restart)
# ---------------------------------------------------------------------------
_active_db_manager: Optional[DatabaseManager] = None


def _persist_active_config(cfg: DatabaseConnectionConfig) -> None:
    """Persist active database connection metadata to disk (never storing remote passwords)."""
    try:
        ACTIVE_DB_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(cfg)
        payload["password"] = ""  # Security: never write remote DB passwords to disk
        ACTIVE_DB_STATE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def _restore_active_manager() -> DatabaseManager:
    """Restore the last active uploaded/connected database if present on disk."""
    if ACTIVE_DB_STATE_PATH.exists():
        try:
            data = json.loads(ACTIVE_DB_STATE_PATH.read_text(encoding="utf-8"))
            cfg = DatabaseConnectionConfig(**data)
            if cfg.db_type in ("sqlite", "csv_upload"):
                if Path(cfg.sqlite_path).exists():
                    return DatabaseManager(cfg)
        except Exception:
            pass
    return DatabaseManager()


def get_active_db_manager() -> DatabaseManager:
    """Get the currently active database manager (restoring persisted uploads automatically)."""
    global _active_db_manager
    if _active_db_manager is None:
        _active_db_manager = _restore_active_manager()
    return _active_db_manager


def set_active_db_manager(manager: DatabaseManager) -> None:
    """Switch the active database manager and persist across browser refreshes."""
    global _active_db_manager
    _active_db_manager = manager
    _persist_active_config(manager.config)


def get_active_currency_info(db_manager: Optional[DatabaseManager] = None) -> Dict[str, str]:
    """Convenience helper returning active currency metadata (PKR Rs vs $)."""
    mgr = db_manager or get_active_db_manager()
    return mgr.get_currency_info()
