"""Schema grounding and few-shot examples for the text-to-SQL agent."""

# ---------------------------------------------------------------------------
# Complete schema description for LLM grounding
# ---------------------------------------------------------------------------

DATABASE_SCHEMA = """
## Database Schema: E-Commerce Analytics

### Tables

**customers**
| Column | Type | Notes |
|---|---|---|
| customer_id | INTEGER | Primary key |
| first_name | TEXT | |
| last_name | TEXT | |
| email | TEXT | Unique |
| city | TEXT | |
| state | TEXT | |
| country | TEXT | |
| signup_date | DATE | Format: YYYY-MM-DD |
| customer_segment | TEXT | One of: 'Regular', 'Premium', 'VIP' |

**categories**
| Column | Type | Notes |
|---|---|---|
| category_id | INTEGER | Primary key |
| category_name | TEXT | Unique |
| parent_category_id | INTEGER | FK → categories.category_id, NULL for top-level |

**products**
| Column | Type | Notes |
|---|---|---|
| product_id | INTEGER | Primary key |
| product_name | TEXT | |
| category_id | INTEGER | FK → categories.category_id |
| brand | TEXT | |
| price | DECIMAL(10,2) | Selling price |
| cost | DECIMAL(10,2) | Cost price |
| stock_quantity | INTEGER | |
| is_active | BOOLEAN | 1=active, 0=inactive |
| created_date | DATE | Format: YYYY-MM-DD |

**orders**
| Column | Type | Notes |
|---|---|---|
| order_id | INTEGER | Primary key |
| customer_id | INTEGER | FK → customers.customer_id |
| order_date | DATETIME | Format: YYYY-MM-DD HH:MM:SS |
| delivery_date | DATETIME | NULL if not yet delivered |
| status | TEXT | One of: 'Pending', 'Processing', 'Shipped', 'Delivered', 'Cancelled', 'Returned' |
| total_amount | DECIMAL(10,2) | |
| discount_amount | DECIMAL(10,2) | Default 0 |
| payment_method | TEXT | One of: 'Credit Card', 'Debit Card', 'PayPal', 'Bank Transfer', 'Cash on Delivery' |

**order_items**
| Column | Type | Notes |
|---|---|---|
| item_id | INTEGER | Primary key |
| order_id | INTEGER | FK → orders.order_id |
| product_id | INTEGER | FK → products.product_id |
| quantity | INTEGER | |
| unit_price | DECIMAL(10,2) | Price at time of order |
| subtotal | DECIMAL(10,2) | quantity × unit_price |

**reviews**
| Column | Type | Notes |
|---|---|---|
| review_id | INTEGER | Primary key |
| product_id | INTEGER | FK → products.product_id |
| customer_id | INTEGER | FK → customers.customer_id |
| rating | INTEGER | 1-5 |
| review_text | TEXT | |
| review_date | DATE | Format: YYYY-MM-DD |

### Key Relationships
- orders.customer_id → customers.customer_id
- order_items.order_id → orders.order_id
- order_items.product_id → products.product_id
- products.category_id → categories.category_id
- categories.parent_category_id → categories.category_id (self-referencing)
- reviews.product_id → products.product_id
- reviews.customer_id → customers.customer_id

### Important Notes
- Revenue = SUM(order_items.subtotal) for the relevant orders
- Profit = Revenue - Cost (use products.cost × quantity for cost calculations)
- Use order_date for time-based filtering unless delivery_date is explicitly mentioned
- "Last month" is relative to the current date
- Cancelled and Returned orders should typically be excluded from revenue calculations unless specifically asked about
"""

# ---------------------------------------------------------------------------
# Few-shot examples for the LLM
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = [
    {
        "question": "What were the top 5 products by revenue last month?",
        "sql": (
            "SELECT p.product_name, SUM(oi.subtotal) AS revenue\n"
            "FROM order_items oi\n"
            "JOIN orders o ON oi.order_id = o.order_id\n"
            "JOIN products p ON oi.product_id = p.product_id\n"
            "WHERE strftime('%Y-%m', o.order_date) = strftime('%Y-%m', date('now', '-1 month'))\n"
            "  AND o.status NOT IN ('Cancelled', 'Returned')\n"
            "GROUP BY p.product_id, p.product_name\n"
            "ORDER BY revenue DESC\n"
            "LIMIT 5;"
        ),
        "explanation": (
            "Joins order_items with orders and products, filters to last month "
            "excluding cancelled/returned orders, groups by product, and returns "
            "top 5 by total revenue."
        ),
    },
    {
        "question": "How many new customers signed up each month this year?",
        "sql": (
            "SELECT strftime('%Y-%m', signup_date) AS month,\n"
            "       COUNT(*) AS new_customers\n"
            "FROM customers\n"
            "WHERE strftime('%Y', signup_date) = strftime('%Y', date('now'))\n"
            "GROUP BY month\n"
            "ORDER BY month;"
        ),
        "explanation": (
            "Counts customers grouped by their signup month for the current year."
        ),
    },
    {
        "question": "What is the average order value by customer segment?",
        "sql": (
            "SELECT c.customer_segment,\n"
            "       ROUND(AVG(o.total_amount), 2) AS avg_order_value,\n"
            "       COUNT(o.order_id) AS total_orders\n"
            "FROM orders o\n"
            "JOIN customers c ON o.customer_id = c.customer_id\n"
            "WHERE o.status NOT IN ('Cancelled', 'Returned')\n"
            "GROUP BY c.customer_segment\n"
            "ORDER BY avg_order_value DESC;"
        ),
        "explanation": (
            "Calculates average order value per customer segment, excluding "
            "cancelled and returned orders."
        ),
    },
    {
        "question": "Which categories have the highest return rate?",
        "sql": (
            "SELECT cat.category_name,\n"
            "       COUNT(CASE WHEN o.status = 'Returned' THEN 1 END) AS returned_orders,\n"
            "       COUNT(o.order_id) AS total_orders,\n"
            "       ROUND(100.0 * COUNT(CASE WHEN o.status = 'Returned' THEN 1 END) / COUNT(o.order_id), 2) AS return_rate_pct\n"
            "FROM orders o\n"
            "JOIN order_items oi ON o.order_id = oi.order_id\n"
            "JOIN products p ON oi.product_id = p.product_id\n"
            "JOIN categories cat ON p.category_id = cat.category_id\n"
            "GROUP BY cat.category_id, cat.category_name\n"
            "HAVING total_orders >= 10\n"
            "ORDER BY return_rate_pct DESC\n"
            "LIMIT 10;"
        ),
        "explanation": (
            "Calculates return rate by category, requiring at least 10 orders "
            "for statistical significance."
        ),
    },
    {
        "question": "Show me the monthly revenue trend for 2025",
        "sql": (
            "SELECT strftime('%Y-%m', o.order_date) AS month,\n"
            "       ROUND(SUM(oi.subtotal), 2) AS revenue,\n"
            "       COUNT(DISTINCT o.order_id) AS num_orders\n"
            "FROM orders o\n"
            "JOIN order_items oi ON o.order_id = oi.order_id\n"
            "WHERE strftime('%Y', o.order_date) = '2025'\n"
            "  AND o.status NOT IN ('Cancelled', 'Returned')\n"
            "GROUP BY month\n"
            "ORDER BY month;"
        ),
        "explanation": (
            "Aggregates revenue and order count by month for the year 2025."
        ),
    },
    {
        "question": "Who are the top 10 customers by total spending?",
        "sql": (
            "SELECT c.customer_id,\n"
            "       c.first_name || ' ' || c.last_name AS customer_name,\n"
            "       c.customer_segment, c.email,\n"
            "       ROUND(SUM(o.total_amount), 2) AS total_spent,\n"
            "       COUNT(o.order_id) AS num_orders\n"
            "FROM customers c\n"
            "JOIN orders o ON c.customer_id = o.customer_id\n"
            "WHERE o.status NOT IN ('Cancelled', 'Returned')\n"
            "GROUP BY c.customer_id, customer_name, c.customer_segment, c.email\n"
            "ORDER BY total_spent DESC\n"
            "LIMIT 10;"
        ),
        "explanation": (
            "Ranks customers by their total spending across all non-cancelled/"
            "returned orders."
        ),
    },
    {
        "question": "What's the profit margin for each brand?",
        "sql": (
            "SELECT p.brand,\n"
            "       ROUND(SUM(oi.subtotal), 2) AS total_revenue,\n"
            "       ROUND(SUM(p.cost * oi.quantity), 2) AS total_cost,\n"
            "       ROUND(SUM(oi.subtotal) - SUM(p.cost * oi.quantity), 2) AS profit,\n"
            "       ROUND(100.0 * (SUM(oi.subtotal) - SUM(p.cost * oi.quantity)) / SUM(oi.subtotal), 2) AS margin_pct\n"
            "FROM order_items oi\n"
            "JOIN products p ON oi.product_id = p.product_id\n"
            "JOIN orders o ON oi.order_id = o.order_id\n"
            "WHERE o.status NOT IN ('Cancelled', 'Returned')\n"
            "GROUP BY p.brand\n"
            "ORDER BY margin_pct DESC;"
        ),
        "explanation": (
            "Calculates profit margin per brand using product cost and sale price."
        ),
    },
    {
        "question": "How many orders are currently pending or processing?",
        "sql": (
            "SELECT status, COUNT(*) AS order_count\n"
            "FROM orders\n"
            "WHERE status IN ('Pending', 'Processing')\n"
            "GROUP BY status;"
        ),
        "explanation": "Counts orders with Pending or Processing status.",
    },
]


def get_schema_prompt() -> str:
    """Return the full schema prompt with few-shot examples for LLM grounding."""
    examples_text = "\n\n".join(
        f"**Q:** {ex['question']}\n```sql\n{ex['sql']}\n```\n**Why:** {ex['explanation']}"
        for ex in FEW_SHOT_EXAMPLES
    )

    return f"""{DATABASE_SCHEMA}

## Example Question-to-SQL Pairs

{examples_text}
"""
