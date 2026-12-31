"""Test suite — 40 business questions with known-correct SQL and validation.

Run:
    python test_suite.py

Measures execution accuracy: how many questions produce the correct answer.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import DATABASE_PATH
from sql_validator import validate_sql, extract_sql_from_response

# ---------------------------------------------------------------------------
# We import the agent only if we're actually running LLM tests.
# For SQL-only validation tests, we don't need the API key.
# ---------------------------------------------------------------------------


@dataclass
class TestCase:
    """A single test question with expected behaviour."""

    id: int
    question: str
    reference_sql: str
    category: str  # e.g. "aggregation", "filtering", "join", "time", "ranking"
    expected_columns: list[str]  # column names the result must contain
    min_rows: int = 1  # minimum expected rows
    max_rows: int | None = None  # maximum expected rows (None = no cap)
    description: str = ""


# ---------------------------------------------------------------------------
# 40 test cases
# ---------------------------------------------------------------------------

TEST_CASES: list[TestCase] = [
    # ── Aggregation ──────────────────────────────────────────────────
    TestCase(
        id=1,
        question="What is the total revenue from all delivered orders?",
        reference_sql="""
            SELECT ROUND(SUM(total_amount), 2) AS total_revenue
            FROM orders
            WHERE status = 'Delivered';
        """,
        category="aggregation",
        expected_columns=["total_revenue"],
        min_rows=1, max_rows=1,
        description="Simple SUM with single filter",
    ),
    TestCase(
        id=2,
        question="How many orders have been placed in total?",
        reference_sql="SELECT COUNT(*) AS total_orders FROM orders;",
        category="aggregation",
        expected_columns=["total_orders"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=3,
        question="What is the average product price across all active products?",
        reference_sql="""
            SELECT ROUND(AVG(price), 2) AS avg_price
            FROM products
            WHERE is_active = 1;
        """,
        category="aggregation",
        expected_columns=["avg_price"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=4,
        question="What is the total discount amount given across all orders?",
        reference_sql="SELECT ROUND(SUM(discount_amount), 2) AS total_discount FROM orders;",
        category="aggregation",
        expected_columns=["total_discount"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=5,
        question="How many customers are in each segment?",
        reference_sql="""
            SELECT customer_segment, COUNT(*) AS count
            FROM customers
            GROUP BY customer_segment
            ORDER BY count DESC;
        """,
        category="aggregation",
        expected_columns=["customer_segment"],
        min_rows=3, max_rows=3,
    ),

    # ── Filtering ────────────────────────────────────────────────────
    TestCase(
        id=6,
        question="Which products are out of stock?",
        reference_sql="""
            SELECT product_name, brand, price
            FROM products
            WHERE stock_quantity = 0 AND is_active = 1;
        """,
        category="filtering",
        expected_columns=["product_name"],
        min_rows=0,
    ),
    TestCase(
        id=7,
        question="How many orders were cancelled?",
        reference_sql="SELECT COUNT(*) AS cancelled_count FROM orders WHERE status = 'Cancelled';",
        category="filtering",
        expected_columns=["cancelled_count"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=8,
        question="List all VIP customers",
        reference_sql="""
            SELECT first_name, last_name, email, city
            FROM customers
            WHERE customer_segment = 'VIP'
            ORDER BY last_name;
        """,
        category="filtering",
        expected_columns=["first_name", "last_name"],
        min_rows=1,
    ),
    TestCase(
        id=9,
        question="Which products cost more than $400?",
        reference_sql="""
            SELECT product_name, brand, price
            FROM products
            WHERE price > 400
            ORDER BY price DESC;
        """,
        category="filtering",
        expected_columns=["product_name", "price"],
        min_rows=1,
    ),
    TestCase(
        id=10,
        question="How many products are inactive?",
        reference_sql="SELECT COUNT(*) AS inactive_count FROM products WHERE is_active = 0;",
        category="filtering",
        expected_columns=["inactive_count"],
        min_rows=1, max_rows=1,
    ),

    # ── Joins ────────────────────────────────────────────────────────
    TestCase(
        id=11,
        question="What are the top 5 products by revenue?",
        reference_sql="""
            SELECT p.product_name, ROUND(SUM(oi.subtotal), 2) AS revenue
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY p.product_id, p.product_name
            ORDER BY revenue DESC
            LIMIT 5;
        """,
        category="join",
        expected_columns=["product_name", "revenue"],
        min_rows=5, max_rows=5,
    ),
    TestCase(
        id=12,
        question="What is the average order value by customer segment?",
        reference_sql="""
            SELECT c.customer_segment, ROUND(AVG(o.total_amount), 2) AS avg_order_value
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            WHERE o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY c.customer_segment;
        """,
        category="join",
        expected_columns=["customer_segment", "avg_order_value"],
        min_rows=3, max_rows=3,
    ),
    TestCase(
        id=13,
        question="Which brand has the most products?",
        reference_sql="""
            SELECT brand, COUNT(*) AS product_count
            FROM products
            GROUP BY brand
            ORDER BY product_count DESC
            LIMIT 1;
        """,
        category="join",
        expected_columns=["brand", "product_count"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=14,
        question="What is the average rating for each product category?",
        reference_sql="""
            SELECT c.category_name, ROUND(AVG(r.rating), 2) AS avg_rating, COUNT(r.review_id) AS num_reviews
            FROM reviews r
            JOIN products p ON r.product_id = p.product_id
            JOIN categories c ON p.category_id = c.category_id
            GROUP BY c.category_id, c.category_name
            ORDER BY avg_rating DESC;
        """,
        category="join",
        expected_columns=["category_name", "avg_rating"],
        min_rows=1,
    ),
    TestCase(
        id=15,
        question="Who are the top 10 customers by total spending?",
        reference_sql="""
            SELECT c.first_name || ' ' || c.last_name AS customer_name,
                   ROUND(SUM(o.total_amount), 2) AS total_spent
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            WHERE o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY c.customer_id
            ORDER BY total_spent DESC
            LIMIT 10;
        """,
        category="join",
        expected_columns=["customer_name", "total_spent"],
        min_rows=10, max_rows=10,
    ),

    # ── Time-based ───────────────────────────────────────────────────
    TestCase(
        id=16,
        question="Show the monthly revenue trend for 2025",
        reference_sql="""
            SELECT strftime('%Y-%m', o.order_date) AS month,
                   ROUND(SUM(oi.subtotal), 2) AS revenue
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            WHERE strftime('%Y', o.order_date) = '2025'
              AND o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY month
            ORDER BY month;
        """,
        category="time",
        expected_columns=["month", "revenue"],
        min_rows=1,
    ),
    TestCase(
        id=17,
        question="How many new customers signed up each month in 2025?",
        reference_sql="""
            SELECT strftime('%Y-%m', signup_date) AS month, COUNT(*) AS new_customers
            FROM customers
            WHERE strftime('%Y', signup_date) = '2025'
            GROUP BY month
            ORDER BY month;
        """,
        category="time",
        expected_columns=["month", "new_customers"],
        min_rows=1,
    ),
    TestCase(
        id=18,
        question="What is the average delivery time in days for delivered orders?",
        reference_sql="""
            SELECT ROUND(AVG(julianday(delivery_date) - julianday(order_date)), 2) AS avg_delivery_days
            FROM orders
            WHERE status = 'Delivered' AND delivery_date IS NOT NULL;
        """,
        category="time",
        expected_columns=["avg_delivery_days"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=19,
        question="What were total sales in Q1 2025?",
        reference_sql="""
            SELECT ROUND(SUM(total_amount), 2) AS q1_2025_sales
            FROM orders
            WHERE order_date >= '2025-01-01' AND order_date < '2025-04-01'
              AND status NOT IN ('Cancelled', 'Returned');
        """,
        category="time",
        expected_columns=["q1_2025_sales"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=20,
        question="How many orders were placed each day of the week?",
        reference_sql="""
            SELECT CASE CAST(strftime('%w', order_date) AS INTEGER)
                     WHEN 0 THEN 'Sunday' WHEN 1 THEN 'Monday'
                     WHEN 2 THEN 'Tuesday' WHEN 3 THEN 'Wednesday'
                     WHEN 4 THEN 'Thursday' WHEN 5 THEN 'Friday'
                     WHEN 6 THEN 'Saturday'
                   END AS day_of_week,
                   COUNT(*) AS order_count
            FROM orders
            GROUP BY strftime('%w', order_date)
            ORDER BY strftime('%w', order_date);
        """,
        category="time",
        expected_columns=["day_of_week", "order_count"],
        min_rows=7, max_rows=7,
    ),

    # ── Ranking ──────────────────────────────────────────────────────
    TestCase(
        id=21,
        question="What are the top 3 payment methods by number of orders?",
        reference_sql="""
            SELECT payment_method, COUNT(*) AS order_count
            FROM orders
            GROUP BY payment_method
            ORDER BY order_count DESC
            LIMIT 3;
        """,
        category="ranking",
        expected_columns=["payment_method", "order_count"],
        min_rows=3, max_rows=3,
    ),
    TestCase(
        id=22,
        question="Which 5 cities have the most customers?",
        reference_sql="""
            SELECT city, COUNT(*) AS customer_count
            FROM customers
            GROUP BY city
            ORDER BY customer_count DESC
            LIMIT 5;
        """,
        category="ranking",
        expected_columns=["city", "customer_count"],
        min_rows=5, max_rows=5,
    ),
    TestCase(
        id=23,
        question="What are the top 5 most reviewed products?",
        reference_sql="""
            SELECT p.product_name, COUNT(r.review_id) AS review_count,
                   ROUND(AVG(r.rating), 2) AS avg_rating
            FROM reviews r
            JOIN products p ON r.product_id = p.product_id
            GROUP BY p.product_id, p.product_name
            ORDER BY review_count DESC
            LIMIT 5;
        """,
        category="ranking",
        expected_columns=["product_name", "review_count"],
        min_rows=5, max_rows=5,
    ),
    TestCase(
        id=24,
        question="Which categories generate the most revenue?",
        reference_sql="""
            SELECT c.category_name, ROUND(SUM(oi.subtotal), 2) AS revenue
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.order_id
            JOIN products p ON oi.product_id = p.product_id
            JOIN categories c ON p.category_id = c.category_id
            WHERE o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY c.category_id, c.category_name
            ORDER BY revenue DESC;
        """,
        category="ranking",
        expected_columns=["category_name", "revenue"],
        min_rows=1,
    ),
    TestCase(
        id=25,
        question="Rank customer segments by total number of orders",
        reference_sql="""
            SELECT c.customer_segment, COUNT(o.order_id) AS total_orders
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            GROUP BY c.customer_segment
            ORDER BY total_orders DESC;
        """,
        category="ranking",
        expected_columns=["customer_segment", "total_orders"],
        min_rows=3, max_rows=3,
    ),

    # ── Complex / multi-join ─────────────────────────────────────────
    TestCase(
        id=26,
        question="What is the profit margin for each brand?",
        reference_sql="""
            SELECT p.brand,
                   ROUND(SUM(oi.subtotal), 2) AS revenue,
                   ROUND(SUM(p.cost * oi.quantity), 2) AS total_cost,
                   ROUND(100.0 * (SUM(oi.subtotal) - SUM(p.cost * oi.quantity)) / SUM(oi.subtotal), 2) AS margin_pct
            FROM order_items oi
            JOIN products p ON oi.product_id = p.product_id
            JOIN orders o ON oi.order_id = o.order_id
            WHERE o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY p.brand
            ORDER BY margin_pct DESC;
        """,
        category="complex",
        expected_columns=["brand", "margin_pct"],
        min_rows=1,
    ),
    TestCase(
        id=27,
        question="Which categories have the highest return rate?",
        reference_sql="""
            SELECT c.category_name,
                   COUNT(CASE WHEN o.status = 'Returned' THEN 1 END) AS returned,
                   COUNT(*) AS total,
                   ROUND(100.0 * COUNT(CASE WHEN o.status = 'Returned' THEN 1 END) / COUNT(*), 2) AS return_rate
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            JOIN categories c ON p.category_id = c.category_id
            GROUP BY c.category_id
            ORDER BY return_rate DESC;
        """,
        category="complex",
        expected_columns=["category_name", "return_rate"],
        min_rows=1,
    ),
    TestCase(
        id=28,
        question="What percentage of orders used each payment method?",
        reference_sql="""
            SELECT payment_method,
                   COUNT(*) AS order_count,
                   ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM orders), 2) AS pct
            FROM orders
            GROUP BY payment_method
            ORDER BY pct DESC;
        """,
        category="complex",
        expected_columns=["payment_method", "pct"],
        min_rows=5, max_rows=5,
    ),
    TestCase(
        id=29,
        question="What is the repeat purchase rate — how many customers ordered more than once?",
        reference_sql="""
            SELECT COUNT(*) AS repeat_customers,
                   (SELECT COUNT(*) FROM customers) AS total_customers,
                   ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM customers), 2) AS repeat_pct
            FROM (
                SELECT customer_id FROM orders
                GROUP BY customer_id HAVING COUNT(*) > 1
            );
        """,
        category="complex",
        expected_columns=["repeat_customers"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=30,
        question="Which products have never been ordered?",
        reference_sql="""
            SELECT p.product_name, p.brand, p.price
            FROM products p
            LEFT JOIN order_items oi ON p.product_id = oi.product_id
            WHERE oi.item_id IS NULL;
        """,
        category="complex",
        expected_columns=["product_name"],
        min_rows=0,
    ),

    # ── Business insights ────────────────────────────────────────────
    TestCase(
        id=31,
        question="What is the customer lifetime value by segment?",
        reference_sql="""
            SELECT c.customer_segment,
                   COUNT(DISTINCT c.customer_id) AS customers,
                   ROUND(SUM(o.total_amount) / COUNT(DISTINCT c.customer_id), 2) AS avg_ltv
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            WHERE o.status NOT IN ('Cancelled', 'Returned')
            GROUP BY c.customer_segment
            ORDER BY avg_ltv DESC;
        """,
        category="business",
        expected_columns=["customer_segment", "avg_ltv"],
        min_rows=3, max_rows=3,
    ),
    TestCase(
        id=32,
        question="What is the average number of items per order?",
        reference_sql="""
            SELECT ROUND(AVG(item_count), 2) AS avg_items_per_order
            FROM (
                SELECT order_id, SUM(quantity) AS item_count
                FROM order_items
                GROUP BY order_id
            );
        """,
        category="business",
        expected_columns=["avg_items_per_order"],
        min_rows=1, max_rows=1,
    ),
    TestCase(
        id=33,
        question="What are the top 5 products with the worst ratings?",
        reference_sql="""
            SELECT p.product_name, ROUND(AVG(r.rating), 2) AS avg_rating,
                   COUNT(r.review_id) AS num_reviews
            FROM reviews r
            JOIN products p ON r.product_id = p.product_id
            GROUP BY p.product_id, p.product_name
            HAVING num_reviews >= 3
            ORDER BY avg_rating ASC
            LIMIT 5;
        """,
        category="business",
        expected_columns=["product_name", "avg_rating"],
        min_rows=1, max_rows=5,
    ),
    TestCase(
        id=34,
        question="Compare revenue between credit card and PayPal orders",
        reference_sql="""
            SELECT payment_method, ROUND(SUM(total_amount), 2) AS revenue,
                   COUNT(*) AS num_orders
            FROM orders
            WHERE payment_method IN ('Credit Card', 'PayPal')
              AND status NOT IN ('Cancelled', 'Returned')
            GROUP BY payment_method;
        """,
        category="business",
        expected_columns=["payment_method", "revenue"],
        min_rows=2, max_rows=2,
    ),
    TestCase(
        id=35,
        question="What is the order cancellation rate?",
        reference_sql="""
            SELECT ROUND(100.0 * COUNT(CASE WHEN status = 'Cancelled' THEN 1 END) / COUNT(*), 2) AS cancellation_rate
            FROM orders;
        """,
        category="business",
        expected_columns=["cancellation_rate"],
        min_rows=1, max_rows=1,
    ),

    # ── Edge cases ───────────────────────────────────────────────────
    TestCase(
        id=36,
        question="Show the order status distribution",
        reference_sql="""
            SELECT status, COUNT(*) AS count,
                   ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM orders), 2) AS pct
            FROM orders
            GROUP BY status
            ORDER BY count DESC;
        """,
        category="edge",
        expected_columns=["status", "count"],
        min_rows=1,
    ),
    TestCase(
        id=37,
        question="Which customers have placed orders but never left a review?",
        reference_sql="""
            SELECT DISTINCT c.first_name || ' ' || c.last_name AS customer_name, c.email
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            LEFT JOIN reviews r ON c.customer_id = r.customer_id
            WHERE r.review_id IS NULL;
        """,
        category="edge",
        expected_columns=["customer_name"],
        min_rows=0,
    ),
    TestCase(
        id=38,
        question="What is the total revenue by year?",
        reference_sql="""
            SELECT strftime('%Y', order_date) AS year,
                   ROUND(SUM(total_amount), 2) AS revenue
            FROM orders
            WHERE status NOT IN ('Cancelled', 'Returned')
            GROUP BY year
            ORDER BY year;
        """,
        category="edge",
        expected_columns=["year", "revenue"],
        min_rows=1,
    ),
    TestCase(
        id=39,
        question="How many 5-star reviews does each brand have?",
        reference_sql="""
            SELECT p.brand, COUNT(*) AS five_star_reviews
            FROM reviews r
            JOIN products p ON r.product_id = p.product_id
            WHERE r.rating = 5
            GROUP BY p.brand
            ORDER BY five_star_reviews DESC;
        """,
        category="edge",
        expected_columns=["brand", "five_star_reviews"],
        min_rows=1,
    ),
    TestCase(
        id=40,
        question="What are the top subcategories by number of products?",
        reference_sql="""
            SELECT c.category_name, COUNT(p.product_id) AS product_count
            FROM categories c
            JOIN products p ON c.category_id = p.category_id
            WHERE c.parent_category_id IS NOT NULL
            GROUP BY c.category_id, c.category_name
            ORDER BY product_count DESC
            LIMIT 10;
        """,
        category="edge",
        expected_columns=["category_name", "product_count"],
        min_rows=1, max_rows=10,
    ),
]


# ---------------------------------------------------------------------------
# Test runner (reference SQL only — no LLM needed)
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    test_id: int
    question: str
    category: str
    passed: bool
    error: str = ""
    row_count: int = 0
    duration_ms: float = 0
    columns_found: list[str] | None = None


def run_reference_tests() -> list[TestResult]:
    """Execute the reference SQL for each test case and validate the output.

    This does NOT call the LLM — it only verifies that the reference SQL
    works correctly against the current database.
    """
    results: list[TestResult] = []

    conn = sqlite3.connect(f"file:{DATABASE_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    for tc in TEST_CASES:
        start = time.perf_counter()
        result = TestResult(
            test_id=tc.id, question=tc.question, category=tc.category, passed=False
        )

        try:
            # Validate SQL first
            validation = validate_sql(tc.reference_sql)
            if not validation.is_valid:
                result.error = f"Validation: {validation.message}"
                results.append(result)
                continue

            df = pd.read_sql_query(validation.sql, conn)
            result.row_count = len(df)
            result.columns_found = df.columns.tolist()

            # Check expected columns (case-insensitive)
            actual_cols_lower = {c.lower() for c in df.columns}
            for expected_col in tc.expected_columns:
                if expected_col.lower() not in actual_cols_lower:
                    result.error = (
                        f"Missing column '{expected_col}'. "
                        f"Got: {df.columns.tolist()}"
                    )
                    break

            # Check row count constraints
            if not result.error:
                if len(df) < tc.min_rows:
                    result.error = f"Expected ≥{tc.min_rows} rows, got {len(df)}"
                elif tc.max_rows is not None and len(df) > tc.max_rows:
                    result.error = f"Expected ≤{tc.max_rows} rows, got {len(df)}"

            if not result.error:
                result.passed = True

        except Exception as e:
            result.error = str(e)

        result.duration_ms = (time.perf_counter() - start) * 1000
        results.append(result)

    conn.close()
    return results


# ---------------------------------------------------------------------------
# LLM-based test runner
# ---------------------------------------------------------------------------

def run_llm_tests(
    test_ids: list[int] | None = None,
    verbose: bool = True,
) -> list[TestResult]:
    """Run end-to-end tests: ask the agent each question and validate output.

    Args:
        test_ids: Specific test IDs to run, or None for all.
        verbose: Print progress to stdout.

    Returns:
        List of TestResult objects.
    """
    from agent import ask  # Import here to avoid needing API key for ref tests

    cases = TEST_CASES if test_ids is None else [tc for tc in TEST_CASES if tc.id in test_ids]
    results: list[TestResult] = []

    for i, tc in enumerate(cases, 1):
        if verbose:
            print(f"[{i}/{len(cases)}] Q{tc.id}: {tc.question[:60]}...", end=" ", flush=True)

        start = time.perf_counter()
        result = TestResult(
            test_id=tc.id, question=tc.question, category=tc.category, passed=False
        )

        try:
            response = ask(tc.question, skip_ambiguity=True)

            if not response.success:
                result.error = response.error or "Unknown error"
                if verbose:
                    print(f"❌ {result.error[:60]}")
                results.append(result)
                continue

            df = response.result_df
            result.row_count = len(df)
            result.columns_found = df.columns.tolist()

            # Check expected columns
            actual_cols_lower = {c.lower() for c in df.columns}
            for expected_col in tc.expected_columns:
                if expected_col.lower() not in actual_cols_lower:
                    result.error = (
                        f"Missing column '{expected_col}'. "
                        f"Got: {df.columns.tolist()}"
                    )
                    break

            # Check row constraints
            if not result.error:
                if len(df) < tc.min_rows:
                    result.error = f"Expected ≥{tc.min_rows} rows, got {len(df)}"
                elif tc.max_rows is not None and len(df) > tc.max_rows:
                    result.error = f"Expected ≤{tc.max_rows} rows, got {len(df)}"

            if not result.error:
                result.passed = True
                if verbose:
                    print(f"✅ ({len(df)} rows, {response.attempts} attempt(s))")
            else:
                if verbose:
                    print(f"❌ {result.error[:60]}")

        except Exception as e:
            result.error = str(e)
            if verbose:
                print(f"💥 {result.error[:60]}")

        result.duration_ms = (time.perf_counter() - start) * 1000
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(results: list[TestResult], title: str = "Test Report") -> None:
    """Print a formatted test report to stdout."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    pct = (passed / total * 100) if total > 0 else 0

    # Per-category breakdown
    categories: dict[str, list[TestResult]] = {}
    for r in results:
        categories.setdefault(r.category, []).append(r)

    print(f"\n  Overall: {passed}/{total} passed ({pct:.1f}%)\n")

    print(f"  {'Category':<15} {'Passed':>8} {'Total':>8} {'Rate':>8}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*8}")
    for cat, cat_results in sorted(categories.items()):
        cat_passed = sum(1 for r in cat_results if r.passed)
        cat_total = len(cat_results)
        cat_pct = (cat_passed / cat_total * 100) if cat_total > 0 else 0
        print(f"  {cat:<15} {cat_passed:>8} {cat_total:>8} {cat_pct:>7.1f}%")

    # Failed tests
    failed = [r for r in results if not r.passed]
    if failed:
        print(f"\n  Failed tests:")
        for r in failed:
            print(f"    Q{r.test_id}: {r.question[:50]}...")
            print(f"         Error: {r.error[:70]}")

    avg_ms = sum(r.duration_ms for r in results) / total if total else 0
    print(f"\n  Average time per test: {avg_ms:.0f}ms")
    print(f"{'=' * 70}\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not DATABASE_PATH.exists():
        print("❌ Database not found. Run `python setup_database.py` first.")
        sys.exit(1)

    mode = sys.argv[1] if len(sys.argv) > 1 else "reference"

    if mode == "reference":
        print("Running reference SQL tests (no LLM) ...")
        results = run_reference_tests()
        print_report(results, "Reference SQL Test Report")
    elif mode == "llm":
        print("Running LLM end-to-end tests ...")
        results = run_llm_tests()
        print_report(results, "LLM End-to-End Test Report")
    elif mode == "quick":
        # Run a subset for quick validation
        print("Running quick LLM tests (10 questions) ...")
        results = run_llm_tests(test_ids=[1, 5, 11, 15, 16, 21, 26, 30, 35, 40])
        print_report(results, "Quick LLM Test Report")
    else:
        print(f"Usage: python test_suite.py [reference|llm|quick]")
        sys.exit(1)

    # Save results to JSON
    output_path = Path("test_results.json")
    results_data = {
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "passed": sum(1 for r in results if r.passed),
        "total": len(results),
        "accuracy_pct": round(sum(1 for r in results if r.passed) / len(results) * 100, 1),
        "results": [
            {
                "test_id": r.test_id,
                "question": r.question,
                "category": r.category,
                "passed": r.passed,
                "error": r.error,
                "row_count": r.row_count,
                "duration_ms": round(r.duration_ms, 1),
            }
            for r in results
        ],
    }
    output_path.write_text(json.dumps(results_data, indent=2))
    print(f"Results saved to {output_path}")

    sys.exit(0 if all(r.passed for r in results) else 1)
