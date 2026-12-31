"""Automated Exploratory Data Analysis (EDA) & Data Cleaning Engine.

Provides enterprise-grade:
1. Data Health & Quality Scoring (0 - 100%)
2. Comprehensive Automated EDA Profiling (Missingness, Duplicates, Types, Cardinality, Outliers, Skewness)
3. Automated & Customized Cleaning Engine:
   - Column name standardization (snake_case, symbol stripping)
   - Numeric string sanitization (currency symbols, commas, percentages -> Float/Int)
   - Missing value imputation (Median, Mean, Mode, Zero, "Unknown")
   - Deduplication
   - Text standardization & whitespace trimming
   - Date format normalization (ISO YYYY-MM-DD)
   - IQR-based Outlier capping
4. Before vs. After Cleaning Audit Trail with Health Score Differential
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ColumnDiagnostic:
    """Detailed EDA diagnostics for a single column."""
    name: str
    original_type: str
    inferred_type: str  # "numeric", "categorical", "datetime", "text", "boolean", "id"
    total_count: int
    null_count: int
    null_percentage: float
    unique_count: int
    cardinality_ratio: float
    outlier_count: int = 0
    stats: Dict[str, Any] = field(default_factory=dict)
    sample_values: List[Any] = field(default_factory=list)
    has_mixed_types: bool = False
    has_currency_symbols: bool = False


@dataclass
class DataIssue:
    """An identified anomaly or data quality issue."""
    severity: str  # "critical", "warning", "info"
    column: Optional[str]
    issue_type: str
    description: str
    recommended_fix: str


@dataclass
class EDAReport:
    """Comprehensive Automated EDA & Health Scorecard."""
    table_name: str
    total_rows: int
    total_columns: int
    total_cells: int
    total_missing_cells: int
    missing_cells_percentage: float
    duplicate_rows_count: int
    duplicate_rows_percentage: float
    memory_usage_mb: float
    health_score: int  # 0 to 100
    health_grade: str  # "Excellent", "Good", "Fair", "Needs Cleaning"
    column_diagnostics: Dict[str, ColumnDiagnostic] = field(default_factory=dict)
    issues: List[DataIssue] = field(default_factory=list)


@dataclass
class CleaningOptions:
    """Options for data cleaning."""
    standardize_column_names: bool = True
    remove_duplicates: bool = True
    clean_numeric_strings: bool = True
    standardize_text_casing: bool = True
    parse_dates: bool = True
    numeric_imputation: str = "median"  # "median", "mean", "zero", "drop", "none"
    categorical_imputation: str = "mode"  # "mode", "unknown", "drop", "none"
    cap_outliers_iqr: bool = False


@dataclass
class CleaningAuditLog:
    """Audit trail detailing all transformations applied during cleaning."""
    table_name: str
    initial_rows: int
    final_rows: int
    rows_dropped: int
    initial_health_score: int
    final_health_score: int
    score_delta: int
    actions_taken: List[str] = field(default_factory=list)
    columns_renamed: Dict[str, str] = field(default_factory=dict)
    missing_imputed: Dict[str, str] = field(default_factory=dict)
    types_converted: Dict[str, str] = field(default_factory=dict)
    outliers_capped: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# EDA & Health Score Profiler
# ---------------------------------------------------------------------------

def generate_eda_report(df: pd.DataFrame, table_name: str = "Dataset") -> EDAReport:
    """Run full automated exploratory data analysis and compute Data Health Score."""
    total_rows = len(df)
    total_cols = len(df.columns)
    total_cells = total_rows * total_cols if total_rows > 0 and total_cols > 0 else 0

    if total_rows == 0 or total_cols == 0:
        return EDAReport(
            table_name=table_name,
            total_rows=total_rows,
            total_columns=total_cols,
            total_cells=0,
            total_missing_cells=0,
            missing_cells_percentage=0.0,
            duplicate_rows_count=0,
            duplicate_rows_percentage=0.0,
            memory_usage_mb=0.0,
            health_score=0,
            health_grade="Empty Dataset",
        )

    # Missing and duplicates
    total_missing = int(df.isna().sum().sum())
    missing_pct = round((total_missing / total_cells * 100), 2) if total_cells > 0 else 0.0

    duplicate_rows = int(df.duplicated().sum())
    dup_pct = round((duplicate_rows / total_rows * 100), 2) if total_rows > 0 else 0.0

    mem_usage = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)

    col_diag: Dict[str, ColumnDiagnostic] = {}
    issues: List[DataIssue] = []

    # Check for duplicate rows issue
    if duplicate_rows > 0:
        issues.append(DataIssue(
            severity="warning" if dup_pct < 10 else "critical",
            column=None,
            issue_type="duplicate_rows",
            description=f"Found {duplicate_rows:,} exact duplicate rows ({dup_pct}% of total records).",
            recommended_fix="Deduplicate identical rows to avoid inflated aggregations and duplicate metrics.",
        ))

    # Evaluate column names for issues
    dirty_col_names = []
    for col in df.columns:
        c_str = str(col)
        if re.search(r"[^\w]", c_str) or c_str != c_str.strip() or c_str != c_str.lower():
            dirty_col_names.append(c_str)
    if dirty_col_names:
        issues.append(DataIssue(
            severity="info",
            column=None,
            issue_type="unstandardized_headers",
            description=f"{len(dirty_col_names)} columns have spaces, uppercase, or special characters (e.g. `{dirty_col_names[0]}`).",
            recommended_fix="Standardize headers into clean snake_case for seamless, syntax-safe SQL queries.",
        ))

    # Detailed Column-by-Column Diagnostics
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_pct = round((null_count / total_rows * 100), 2)
        unique_cnt = int(series.nunique(dropna=True))
        cardinality_ratio = round(unique_cnt / total_rows, 4) if total_rows > 0 else 0.0

        # Sample values
        sample_vals = series.dropna().head(5).tolist()

        # Inferred type detection
        inferred = "text"
        has_currency = False
        outlier_count = 0
        stats: Dict[str, Any] = {}

        if pd.api.types.is_numeric_dtype(series):
            inferred = "numeric"
            valid_nums = series.dropna()
            if len(valid_nums) > 0:
                q1 = float(valid_nums.quantile(0.25))
                q3 = float(valid_nums.quantile(0.75))
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outlier_count = int(((valid_nums < lower_bound) | (valid_nums > upper_bound)).sum())

                stats = {
                    "min": float(valid_nums.min()),
                    "q25": q1,
                    "median": float(valid_nums.median()),
                    "mean": round(float(valid_nums.mean()), 2),
                    "q75": q3,
                    "max": float(valid_nums.max()),
                    "std": round(float(valid_nums.std()), 2) if len(valid_nums) > 1 else 0.0,
                    "skewness": round(float(valid_nums.skew()), 2) if len(valid_nums) > 2 else 0.0,
                }
        elif pd.api.types.is_datetime64_any_dtype(series):
            inferred = "datetime"
            valid_dates = series.dropna()
            if len(valid_dates) > 0:
                stats = {"min": str(valid_dates.min()), "max": str(valid_dates.max())}
        else:
            # Check if object column actually contains currency or numbers stored as strings
            non_null_samples = [str(x).strip() for x in series.dropna().head(30)]
            currency_match = sum(1 for x in non_null_samples if re.search(r"[\$€£,]", x) and re.search(r"\d", x))
            number_match = sum(1 for x in non_null_samples if re.match(r"^-?\d+(\.\d+)?$", x.replace(",", "").replace("$", "").replace("€", "").replace("£", "")))

            if len(non_null_samples) > 0 and currency_match / len(non_null_samples) >= 0.5:
                has_currency = True
                inferred = "numeric_string"
            elif len(non_null_samples) > 0 and number_match / len(non_null_samples) >= 0.8:
                inferred = "numeric_string"
            elif any(k in str(col).lower() for k in ["date", "time", "day", "created", "timestamp", "signup", "delivery"]):
                inferred = "datetime_string"
            elif cardinality_ratio <= 0.05 or unique_cnt <= 20:
                inferred = "categorical"
                top_vals = series.value_counts().head(4).to_dict()
                stats = {"top_categories": {str(k): int(v) for k, v in top_vals.items()}}
            elif "id" in str(col).lower() or cardinality_ratio >= 0.95:
                inferred = "id"
            else:
                inferred = "text"

        # Register column issues
        if null_pct > 0:
            severity = "critical" if null_pct > 30 else ("warning" if null_pct > 5 else "info")
            issues.append(DataIssue(
                severity=severity,
                column=str(col),
                issue_type="missing_values",
                description=f"Column `{col}` has {null_count:,} missing values ({null_pct}%).",
                recommended_fix=f"Impute with {'median' if inferred in ('numeric', 'numeric_string') else 'mode / Unknown'} or drop empty records.",
            ))

        if has_currency or inferred == "numeric_string":
            issues.append(DataIssue(
                severity="critical",
                column=str(col),
                issue_type="string_encoded_numbers",
                description=f"Column `{col}` contains numerical figures stored as text strings (with currency symbols/commas).",
                recommended_fix="Sanitize and convert to Float to enable SQL SUM, AVG, and mathematical operations.",
            ))

        if outlier_count > 0:
            outlier_pct = round((outlier_count / total_rows * 100), 2)
            if outlier_pct > 2.0:
                issues.append(DataIssue(
                    severity="warning",
                    column=str(col),
                    issue_type="outliers",
                    description=f"Column `{col}` has {outlier_count:,} statistical outliers ({outlier_pct}% outside 1.5×IQR).",
                    recommended_fix="Cap extreme values at IQR thresholds or review for data entry anomalies.",
                ))

        if unique_cnt == 1 and total_rows > 1:
            issues.append(DataIssue(
                severity="info",
                column=str(col),
                issue_type="constant_column",
                description=f"Column `{col}` is single-valued (zero variance: `{sample_vals[0] if sample_vals else 'N/A'}`).",
                recommended_fix="Review whether this column provides analytical value or can be omitted.",
            ))

        col_diag[str(col)] = ColumnDiagnostic(
            name=str(col),
            original_type=str(series.dtype),
            inferred_type=inferred,
            total_count=total_rows,
            null_count=null_count,
            null_percentage=null_pct,
            unique_count=unique_cnt,
            cardinality_ratio=cardinality_ratio,
            outlier_count=outlier_count,
            stats=stats,
            sample_values=sample_vals,
            has_currency_symbols=has_currency,
        )

    # Compute Health Score (0 - 100)
    score = 100.0
    # Deductions
    score -= min(35.0, missing_pct * 1.5)  # Max 35 pts penalty for missing data
    score -= min(20.0, dup_pct * 2.0)      # Max 20 pts penalty for duplicates
    # Penalty for string-encoded numbers
    num_string_cols = sum(1 for c in col_diag.values() if c.inferred_type == "numeric_string")
    score -= min(20.0, num_string_cols * 8.0)
    # Penalty for dirty headers
    if dirty_col_names:
        score -= min(10.0, len(dirty_col_names) * 1.0)
    # Penalty for high outlier columns
    outlier_cols = sum(1 for c in col_diag.values() if c.outlier_count > 0)
    score -= min(15.0, outlier_cols * 3.0)

    final_score = max(5, min(100, int(round(score))))

    if final_score >= 90:
        grade = "Excellent"
    elif final_score >= 75:
        grade = "Good"
    elif final_score >= 50:
        grade = "Fair (Needs Cleaning)"
    else:
        grade = "Critical Issues (Action Required)"

    return EDAReport(
        table_name=table_name,
        total_rows=total_rows,
        total_columns=total_cols,
        total_cells=total_cells,
        total_missing_cells=total_missing,
        missing_cells_percentage=missing_pct,
        duplicate_rows_count=duplicate_rows,
        duplicate_rows_percentage=dup_pct,
        memory_usage_mb=mem_usage,
        health_score=final_score,
        health_grade=grade,
        column_diagnostics=col_diag,
        issues=issues,
    )


# ---------------------------------------------------------------------------
# Automated & Custom Cleaning Engine
# ---------------------------------------------------------------------------

def auto_clean_dataframe(
    df: pd.DataFrame,
    options: Optional[CleaningOptions] = None,
    table_name: str = "Dataset",
) -> Tuple[pd.DataFrame, CleaningAuditLog]:
    """Execute automated or customized data cleaning with before-and-after audit scoring."""
    options = options or CleaningOptions()
    clean_df = df.copy()

    # Calculate pre-cleaning EDA report for baseline score
    pre_eda = generate_eda_report(clean_df, table_name=table_name)
    initial_health = pre_eda.health_score
    initial_rows = len(clean_df)

    audit_actions: List[str] = []
    renamed_cols: Dict[str, str] = {}
    imputed_cols: Dict[str, str] = {}
    converted_cols: Dict[str, str] = {}
    outliers_capped: Dict[str, int] = {}

    # 1. Standardize Column Headers
    if options.standardize_column_names:
        new_cols = {}
        used_names = set()
        for c in clean_df.columns:
            clean_name = re.sub(r"[^\w]", "_", str(c)).strip("_").lower()
            clean_name = re.sub(r"_+", "_", clean_name)
            if not clean_name or clean_name[0].isdigit():
                clean_name = f"col_{clean_name}"
            # Ensure unique
            orig_name = clean_name
            counter = 1
            while clean_name in used_names:
                clean_name = f"{orig_name}_{counter}"
                counter += 1
            used_names.add(clean_name)
            if clean_name != str(c):
                new_cols[str(c)] = clean_name

        if new_cols:
            clean_df.rename(columns=new_cols, inplace=True)
            renamed_cols = new_cols
            audit_actions.append(f"Standardized {len(new_cols)} column headers into clean snake_case.")

    # 2. Remove Duplicate Rows
    if options.remove_duplicates:
        dups_before = clean_df.duplicated().sum()
        if dups_before > 0:
            clean_df.drop_duplicates(inplace=True)
            audit_actions.append(f"Removed {dups_before:,} duplicate records.")

    # 3. Clean Numeric Strings (e.g. '$1,250.00' -> 1250.0)
    if options.clean_numeric_strings:
        for col in clean_df.columns:
            if clean_df[col].dtype == object:
                sample_vals = clean_df[col].dropna().astype(str).head(30)
                # Check if values look like numbers with currency or commas
                if len(sample_vals) > 0:
                    cleaned_sample = sample_vals.str.replace(r"[\$€£,%]", "", regex=True).str.strip()
                    is_numeric = pd.to_numeric(cleaned_sample, errors="coerce").notna().sum()
                    if is_numeric / len(sample_vals) >= 0.7:
                        clean_df[col] = (
                            clean_df[col]
                            .astype(str)
                            .str.replace(r"[\$€£,%]", "", regex=True)
                            .str.replace(r"\s+", "", regex=True)
                        )
                        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
                        converted_cols[col] = "Object -> Float64"
                        audit_actions.append(f"Sanitized currency/string column `{col}` into Float numeric.")

    # 4. Standardize Text Whitespace & Casing
    if options.standardize_text_casing:
        for col in clean_df.columns:
            if clean_df[col].dtype == object:
                # Strip leading/trailing whitespace
                clean_df[col] = clean_df[col].astype(str).str.strip()
                # Replace 'nan' or 'none' with true np.nan
                clean_df[col] = clean_df[col].replace(["nan", "None", "NULL", "null", "N/A", "na", ""], np.nan)

    # 5. Parse Dates to Standard ISO Format (YYYY-MM-DD)
    if options.parse_dates:
        for col in clean_df.columns:
            if clean_df[col].dtype == object and any(k in col.lower() for k in ["date", "time", "day", "created", "timestamp", "signup", "delivery"]):
                try:
                    converted_dt = pd.to_datetime(clean_df[col], errors="coerce")
                    if converted_dt.notna().sum() / max(1, len(clean_df[col].dropna())) >= 0.6:
                        clean_df[col] = converted_dt.dt.strftime("%Y-%m-%d %H:%M:%S")
                        converted_cols[col] = "Object -> ISO Datetime"
                        audit_actions.append(f"Standardized date formatting in `{col}` to ISO format.")
                except Exception:
                    pass

    # 6. Missing Value Imputation
    # Numeric columns
    if options.numeric_imputation != "none":
        numeric_cols = clean_df.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            n_null = clean_df[col].isna().sum()
            if n_null > 0:
                if options.numeric_imputation == "median":
                    med_val = clean_df[col].median()
                    clean_df[col] = clean_df[col].fillna(med_val)
                    imputed_cols[col] = f"Median ({med_val:.2f}) into {n_null:,} cells"
                elif options.numeric_imputation == "mean":
                    mean_val = clean_df[col].mean()
                    clean_df[col] = clean_df[col].fillna(mean_val)
                    imputed_cols[col] = f"Mean ({mean_val:.2f}) into {n_null:,} cells"
                elif options.numeric_imputation == "zero":
                    clean_df[col] = clean_df[col].fillna(0)
                    imputed_cols[col] = f"Zero (0) into {n_null:,} cells"
                elif options.numeric_imputation == "drop":
                    clean_df.dropna(subset=[col], inplace=True)

    # Categorical columns
    if options.categorical_imputation != "none":
        cat_cols = clean_df.select_dtypes(exclude=["number"]).columns
        for col in cat_cols:
            n_null = clean_df[col].isna().sum()
            if n_null > 0:
                if options.categorical_imputation == "mode":
                    mode_series = clean_df[col].mode()
                    mode_val = mode_series.iloc[0] if len(mode_series) > 0 else "Unknown"
                    clean_df[col] = clean_df[col].fillna(mode_val)
                    imputed_cols[col] = f"Mode ('{mode_val}') into {n_null:,} cells"
                elif options.categorical_imputation == "unknown":
                    clean_df[col] = clean_df[col].fillna("Unknown")
                    imputed_cols[col] = f"'Unknown' into {n_null:,} cells"
                elif options.categorical_imputation == "drop":
                    clean_df.dropna(subset=[col], inplace=True)
                    clean_df.dropna(subset=[col], inplace=True)

    # 7. IQR Outlier Capping
    if options.cap_outliers_iqr:
        numeric_cols = clean_df.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            valid = clean_df[col].dropna()
            if len(valid) > 10:
                q1 = valid.quantile(0.25)
                q3 = valid.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers_cnt = ((clean_df[col] < lower) | (clean_df[col] > upper)).sum()
                if outliers_cnt > 0:
                    clean_df[col] = clean_df[col].clip(lower=lower, upper=upper)
                    outliers_capped[col] = int(outliers_cnt)
                    audit_actions.append(f"Capped {outliers_cnt:,} outliers in `{col}` using 1.5×IQR boundary.")

    # Calculate post-cleaning EDA report & final health score
    post_eda = generate_eda_report(clean_df, table_name=table_name)
    final_health = post_eda.health_score
    final_rows = len(clean_df)
    rows_dropped = initial_rows - final_rows
    score_delta = final_health - initial_health

    if not audit_actions:
        audit_actions.append("Dataset is already in clean state; no structural changes required.")

    audit_log = CleaningAuditLog(
        table_name=table_name,
        initial_rows=initial_rows,
        final_rows=final_rows,
        rows_dropped=rows_dropped,
        initial_health_score=initial_health,
        final_health_score=final_health,
        score_delta=score_delta,
        actions_taken=audit_actions,
        columns_renamed=renamed_cols,
        missing_imputed=imputed_cols,
        types_converted=converted_cols,
        outliers_capped=outliers_capped,
    )

    return clean_df, audit_log
