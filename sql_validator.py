"""SQL Validator — ensures only safe, read-only SQL is executed.

Uses sqlglot for parsing and validation. Enforces:
- SELECT-only queries (no DML/DDL)
- Automatic LIMIT injection for safety
- Dangerous pattern detection
- AST metadata extraction (tables, joins, aggregations)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from config import DEFAULT_ROW_LIMIT, MAX_ROW_LIMIT, ALLOWED_SQL_TYPES


class ValidationStatus(Enum):
    """Possible outcomes of SQL validation."""
    VALID = "valid"
    MODIFIED = "modified"  # Valid but was modified (e.g., LIMIT added)
    REJECTED = "rejected"


@dataclass
class AstMetadata:
    """Detailed AST metadata extracted by sqlglot for auditing."""
    statement_type: str = "SELECT"
    tables_referenced: list[str] = field(default_factory=list)
    columns_referenced: list[str] = field(default_factory=list)
    has_aggregations: bool = False
    has_joins: bool = False
    join_count: int = 0
    has_group_by: bool = False
    has_order_by: bool = False
    has_limit: bool = False
    limit_value: Optional[int] = None
    ast_tree_summary: str = ""


@dataclass
class ValidationResult:
    """Result of SQL validation.

    Attributes:
        status: Whether the query was accepted, modified, or rejected.
        sql: The validated (possibly modified) SQL string, or ``None``
            when the query is rejected.
        original_sql: The raw SQL as received before any processing.
        message: Human-readable explanation of the validation outcome.
        modifications: List of specific changes applied to the query.
        ast_meta: Detailed AST analysis.
        security_checks: Dictionary of security checks performed.
    """
    status: ValidationStatus
    sql: Optional[str] = None
    original_sql: Optional[str] = None
    message: str = ""
    modifications: list[str] = field(default_factory=list)
    ast_meta: AstMetadata = field(default_factory=AstMetadata)
    security_checks: dict[str, bool] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """Return True when the query is safe to execute."""
        return self.status in (ValidationStatus.VALID, ValidationStatus.MODIFIED)


# ---------------------------------------------------------------------------
# Dangerous SQL patterns that should be rejected even inside SELECT
# ---------------------------------------------------------------------------
DANGEROUS_PATTERNS: list[tuple[str, str]] = [
    (r"\bPRAGMA\b", "PRAGMA inspection commands are restricted"),
    (r"\bATTACH\b", "ATTACH external database statements are forbidden"),
    (r"\bDETACH\b", "DETACH database statements are forbidden"),
    (r"\bLOAD_EXTENSION\b", "C-extension loading is strictly blocked"),
    (r"\bwritefile\b", "File write operations are prohibited"),
    (r"\breadfile\b", "Arbitrary file reads are prohibited"),
    (r"\bsqlite_master\b.*(?:DROP|DELETE|UPDATE)", "System catalog mutation attempt blocked"),
]

BLOCKED_STATEMENT_TYPES: set[str] = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "MERGE",
    "GRANT",
    "REVOKE",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
}


def _extract_ast_metadata(statement: exp.Expression) -> AstMetadata:
    """Extract semantic metadata from the parsed AST."""
    meta = AstMetadata()
    try:
        tables = [table.name for table in statement.find_all(exp.Table) if table.name]
        meta.tables_referenced = sorted(list(set(tables)))

        joins = list(statement.find_all(exp.Join))
        meta.has_joins = len(joins) > 0
        meta.join_count = len(joins)

        aggregates = list(statement.find_all(exp.AggFunc))
        meta.has_aggregations = len(aggregates) > 0

        meta.has_group_by = statement.find(exp.Group) is not None
        meta.has_order_by = statement.find(exp.Order) is not None

        limit_node = statement.find(exp.Limit)
        if limit_node:
            meta.has_limit = True
            expr = limit_node.expression
            if isinstance(expr, exp.Literal) and expr.is_int:
                meta.limit_value = int(expr.this)

        meta.ast_tree_summary = statement.repr_tree() if hasattr(statement, "repr_tree") else type(statement).__name__
    except Exception:
        pass
    return meta


def validate_sql(
    sql: str,
    default_limit: int = DEFAULT_ROW_LIMIT,
    max_limit: int = MAX_ROW_LIMIT,
    dialect: str = "sqlite",
) -> ValidationResult:
    """Validate and sanitize SQL for safe, read-only execution."""
    original_sql = sql.strip()
    modifications: list[str] = []
    checks: dict[str, bool] = {
        "non_empty": False,
        "single_statement": False,
        "no_dangerous_patterns": False,
        "ast_parsed": False,
        "select_only": False,
        "no_nested_mutation": False,
        "row_limit_enforced": False,
    }

    if not original_sql:
        return ValidationResult(
            status=ValidationStatus.REJECTED,
            original_sql=original_sql,
            message="Empty SQL query.",
            security_checks=checks,
        )
    checks["non_empty"] = True

    cleaned = original_sql.rstrip(";").strip()
    if ";" in cleaned:
        return ValidationResult(
            status=ValidationStatus.REJECTED,
            original_sql=original_sql,
            message="Multiple SQL statements detected (Semicolon injection blocked). Only single SELECT queries are allowed.",
            security_checks=checks,
        )
    checks["single_statement"] = True

    upper_sql = cleaned.upper()
    for pattern, message in DANGEROUS_PATTERNS:
        if re.search(pattern, upper_sql, re.IGNORECASE):
            return ValidationResult(
                status=ValidationStatus.REJECTED,
                original_sql=original_sql,
                message=f"Security Guardrail Violation: {message}",
                security_checks=checks,
            )
    checks["no_dangerous_patterns"] = True

    # Map dialect to sqlglot dialect name
    glot_dialect = "postgres" if dialect == "postgres" else ("mysql" if dialect == "mysql" else "sqlite")

    try:
        parsed = sqlglot.parse(cleaned, dialect=glot_dialect)
    except ParseError as exc:
        return ValidationResult(
            status=ValidationStatus.REJECTED,
            original_sql=original_sql,
            message=f"SQL syntax parse error: {exc}",
            security_checks=checks,
        )

    if not parsed or len(parsed) == 0:
        return ValidationResult(
            status=ValidationStatus.REJECTED,
            original_sql=original_sql,
            message="Could not parse SQL query into an Abstract Syntax Tree.",
            security_checks=checks,
        )

    if len(parsed) > 1:
        return ValidationResult(
            status=ValidationStatus.REJECTED,
            original_sql=original_sql,
            message="Multiple SQL statements found in AST tree. Only single queries are allowed.",
            security_checks=checks,
        )

    statement = parsed[0]
    checks["ast_parsed"] = True

    if isinstance(statement, exp.Select):
        stmt_type_name = "SELECT"
    elif isinstance(statement, exp.Union):
        stmt_type_name = "SELECT"
    elif isinstance(statement, exp.Subquery):
        stmt_type_name = "SELECT"
    else:
        stmt_type_name = type(statement).__name__.upper()

    if stmt_type_name not in ALLOWED_SQL_TYPES:
        return ValidationResult(
            status=ValidationStatus.REJECTED,
            original_sql=original_sql,
            message=f"Unauthorized statement type '{stmt_type_name}'. Only read-only SELECT queries are permitted.",
            security_checks=checks,
        )
    checks["select_only"] = True

    for node in statement.walk():
        node_type = type(node).__name__
        if node_type in ("Insert", "Update", "Delete", "Drop", "Create", "Alter", "Truncate"):
            return ValidationResult(
                status=ValidationStatus.REJECTED,
                original_sql=original_sql,
                message=f"Nested mutation detected: '{node_type.upper()}' is forbidden inside read-only queries.",
                security_checks=checks,
            )
    checks["no_nested_mutation"] = True

    try:
        existing_limit = statement.find(exp.Limit)
        if existing_limit is not None:
            limit_expr = existing_limit.expression
            if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
                limit_val = int(limit_expr.this)
                if limit_val > max_limit:
                    existing_limit.set("expression", exp.Literal.number(max_limit))
                    modifications.append(f"LIMIT capped from {limit_val} to {max_limit}")
        else:
            statement = statement.limit(default_limit)
            modifications.append(f"Safety LIMIT {default_limit} automatically injected")
    except Exception:
        if "LIMIT" not in upper_sql:
            cleaned = f"{cleaned}\nLIMIT {default_limit}"
            modifications.append(f"Safety LIMIT {default_limit} automatically injected")

    checks["row_limit_enforced"] = True

    ast_meta = _extract_ast_metadata(statement)
    try:
        final_sql = statement.sql(dialect=glot_dialect, pretty=True)
    except Exception:
        final_sql = cleaned

    status = ValidationStatus.MODIFIED if modifications else ValidationStatus.VALID

    return ValidationResult(
        status=status,
        sql=final_sql,
        original_sql=original_sql,
        message="; ".join(modifications) if modifications else "Query successfully validated and sanitized.",
        modifications=modifications,
        ast_meta=ast_meta,
        security_checks=checks,
    )


def extract_sql_from_response(text: str) -> Optional[str]:
    """Extract SQL from an LLM response with resilient pattern matching."""
    patterns = [
        r"```sql\s*\n(.*?)\n\s*```",
        r"```\s*\n(.*?)\n\s*```",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate.upper().startswith("SELECT") or "SELECT" in candidate.upper():
                return candidate

    match = re.search(r"(SELECT\s+[\s\S]+?)(?:;|\n\n|\Z)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return None
