"""Setup script — creates and populates a realistic e-commerce SQLite database.

Run directly:
    python setup_database.py

The script is idempotent: it drops all tables before recreating them.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

from faker import Faker

from config import DATABASE_PATH

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_CUSTOMERS = 500
NUM_PRODUCTS = 200
NUM_ORDERS = 5000
TARGET_ORDER_ITEMS = 15000
NUM_REVIEWS = 3000

ORDER_DATE_START = date(2024, 1, 1)
ORDER_DATE_END = date(2026, 9, 30)

CUSTOMER_SEGMENTS = ["Regular", "Premium", "VIP"]
SEGMENT_WEIGHTS = [0.60, 0.30, 0.10]

ORDER_STATUSES = ["Pending", "Processing", "Shipped", "Delivered", "Cancelled", "Returned"]
STATUS_WEIGHTS = [0.05, 0.05, 0.10, 0.65, 0.10, 0.05]

PAYMENT_METHODS = ["Credit Card", "Debit Card", "PayPal", "Bank Transfer", "Cash on Delivery"]
PAYMENT_WEIGHTS = [0.35, 0.20, 0.25, 0.10, 0.10]

# Top-level categories and their subcategories
CATEGORY_TREE: dict[str, list[str]] = {
    "Electronics": ["Smartphones", "Laptops", "Tablets", "Headphones"],
    "Clothing": ["Men's Wear", "Women's Wear", "Kids' Wear", "Accessories"],
    "Home & Kitchen": ["Furniture", "Cookware", "Décor", "Storage"],
    "Sports & Outdoors": ["Fitness Equipment", "Camping", "Team Sports"],
    "Books": ["Fiction", "Non-Fiction", "Educational", "Comics"],
    "Beauty & Personal Care": ["Skincare", "Haircare", "Fragrances"],
    "Toys & Games": ["Board Games", "Action Figures", "Puzzles", "Outdoor Toys"],
    "Automotive": ["Car Accessories", "Tools", "Maintenance"],
    "Garden": ["Plants", "Tools & Equipment", "Outdoor Furniture"],
    "Office Supplies": ["Writing", "Paper Products", "Desk Organization"],
}

BRANDS = [
    "TechPro", "StyleMax", "HomeEssentials", "FitGear", "ReadMore",
    "GlowUp", "PlayWorld", "AutoCare", "GreenThumb", "WorkSmart",
    "NexGen", "UrbanEdge", "PureLiving", "PeakPerform", "MindSpark",
    "ZenCraft", "SwiftRun", "EliteChoice", "FreshStart", "CoreValue",
]

REVIEW_TEMPLATES = [
    "Great product! Exactly what I needed.",
    "Good quality for the price.",
    "Disappointed with the quality. Would not buy again.",
    "Excellent! Exceeded my expectations.",
    "Average product. Nothing special.",
    "Fast shipping and great packaging.",
    "Product broke after a week. Very unhappy.",
    "Love it! Already recommended to friends.",
    "Decent but could be improved.",
    "Best purchase I've made this year!",
    "Not worth the money.",
    "Perfect gift for my family.",
    "The description was misleading.",
    "Solid build quality. Very satisfied.",
    "Arrived damaged but customer service was helpful.",
]


# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

DDL_STATEMENTS = """
DROP TABLE IF EXISTS reviews;
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS categories;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    first_name      TEXT    NOT NULL,
    last_name       TEXT    NOT NULL,
    email           TEXT    NOT NULL UNIQUE,
    city            TEXT    NOT NULL,
    state           TEXT    NOT NULL,
    country         TEXT    NOT NULL,
    signup_date     DATE    NOT NULL,
    customer_segment TEXT   NOT NULL CHECK (customer_segment IN ('Regular', 'Premium', 'VIP'))
);

CREATE TABLE categories (
    category_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name      TEXT    NOT NULL UNIQUE,
    parent_category_id INTEGER,
    FOREIGN KEY (parent_category_id) REFERENCES categories (category_id)
);

CREATE TABLE products (
    product_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    product_name   TEXT    NOT NULL,
    category_id    INTEGER NOT NULL,
    brand          TEXT    NOT NULL,
    price          DECIMAL(10,2) NOT NULL,
    cost           DECIMAL(10,2) NOT NULL,
    stock_quantity INTEGER NOT NULL DEFAULT 0,
    is_active      BOOLEAN NOT NULL DEFAULT 1,
    created_date   DATE    NOT NULL,
    FOREIGN KEY (category_id) REFERENCES categories (category_id)
);

CREATE TABLE orders (
    order_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id     INTEGER NOT NULL,
    order_date      DATETIME NOT NULL,
    delivery_date   DATETIME,
    status          TEXT NOT NULL CHECK (status IN ('Pending', 'Processing', 'Shipped', 'Delivered', 'Cancelled', 'Returned')),
    total_amount    DECIMAL(10,2) NOT NULL,
    discount_amount DECIMAL(10,2) NOT NULL DEFAULT 0,
    payment_method  TEXT NOT NULL CHECK (payment_method IN ('Credit Card', 'Debit Card', 'PayPal', 'Bank Transfer', 'Cash on Delivery')),
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);

CREATE TABLE order_items (
    item_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id   INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    unit_price DECIMAL(10,2) NOT NULL,
    subtotal   DECIMAL(10,2) NOT NULL,
    FOREIGN KEY (order_id)   REFERENCES orders   (order_id),
    FOREIGN KEY (product_id) REFERENCES products  (product_id)
);

CREATE TABLE reviews (
    review_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id  INTEGER NOT NULL,
    customer_id INTEGER NOT NULL,
    rating      INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    review_text TEXT,
    review_date DATE NOT NULL,
    FOREIGN KEY (product_id)  REFERENCES products  (product_id),
    FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
);
"""

INDEX_STATEMENTS = """
CREATE INDEX IF NOT EXISTS idx_orders_customer      ON orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_date           ON orders (order_date);
CREATE INDEX IF NOT EXISTS idx_orders_status         ON orders (status);
CREATE INDEX IF NOT EXISTS idx_order_items_order     ON order_items (order_id);
CREATE INDEX IF NOT EXISTS idx_order_items_product   ON order_items (product_id);
CREATE INDEX IF NOT EXISTS idx_products_category     ON products (category_id);
CREATE INDEX IF NOT EXISTS idx_products_brand        ON products (brand);
CREATE INDEX IF NOT EXISTS idx_reviews_product       ON reviews (product_id);
CREATE INDEX IF NOT EXISTS idx_reviews_customer      ON reviews (customer_id);
CREATE INDEX IF NOT EXISTS idx_customers_segment     ON customers (customer_segment);
CREATE INDEX IF NOT EXISTS idx_customers_signup      ON customers (signup_date);
"""


# ---------------------------------------------------------------------------
# Data generators
# ---------------------------------------------------------------------------

def _random_date(start: date, end: date) -> date:
    """Return a random date between *start* and *end* (inclusive)."""
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def _generate_customers(cur: sqlite3.Cursor) -> None:
    """Insert customer rows."""
    used_emails: set[str] = set()
    rows: list[tuple] = []

    for _ in range(NUM_CUSTOMERS):
        first = fake.first_name()
        last = fake.last_name()
        base_email = f"{first.lower()}.{last.lower()}@{fake.free_email_domain()}"
        email = base_email
        counter = 1
        while email in used_emails:
            email = f"{first.lower()}.{last.lower()}{counter}@{fake.free_email_domain()}"
            counter += 1
        used_emails.add(email)

        segment = random.choices(CUSTOMER_SEGMENTS, weights=SEGMENT_WEIGHTS, k=1)[0]
        signup = _random_date(date(2022, 1, 1), date(2026, 9, 30))

        rows.append((
            first, last, email,
            fake.city(), fake.state(), "United States",
            signup.isoformat(), segment,
        ))

    cur.executemany(
        "INSERT INTO customers (first_name, last_name, email, city, state, "
        "country, signup_date, customer_segment) VALUES (?,?,?,?,?,?,?,?)",
        rows,
    )
    print(f"  [+] {len(rows)} customers")


def _generate_categories(cur: sqlite3.Cursor) -> dict[str, int]:
    """Insert categories and return a mapping of name → id."""
    name_to_id: dict[str, int] = {}

    for parent_name, subcategories in CATEGORY_TREE.items():
        cur.execute(
            "INSERT INTO categories (category_name, parent_category_id) VALUES (?, NULL)",
            (parent_name,),
        )
        parent_id = cur.lastrowid
        name_to_id[parent_name] = parent_id

        for sub_name in subcategories:
            cur.execute(
                "INSERT INTO categories (category_name, parent_category_id) VALUES (?, ?)",
                (sub_name, parent_id),
            )
            name_to_id[sub_name] = cur.lastrowid

    print(f"  [+] {len(name_to_id)} categories ({len(CATEGORY_TREE)} top-level)")
    return name_to_id


def _generate_products(cur: sqlite3.Cursor, category_ids: dict[str, int]) -> None:
    """Insert product rows."""
    subcategory_ids = [
        cat_id
        for name, cat_id in category_ids.items()
        if name not in CATEGORY_TREE  # exclude top-level
    ]

    adjectives = [
        "Premium", "Ultra", "Pro", "Essential", "Classic",
        "Advanced", "Compact", "Deluxe", "Smart", "Eco",
    ]
    nouns = {
        "Electronics": ["Gadget", "Device", "System", "Unit"],
        "Clothing": ["Shirt", "Jacket", "Pants", "Hat"],
        "Home & Kitchen": ["Set", "Kit", "Organizer", "Tool"],
        "Sports & Outdoors": ["Gear", "Equipment", "Trainer", "Pack"],
        "Books": ["Guide", "Handbook", "Edition", "Collection"],
        "Beauty & Personal Care": ["Serum", "Cream", "Kit", "Essence"],
        "Toys & Games": ["Set", "Kit", "Pack", "Collection"],
        "Automotive": ["Kit", "Tool", "Accessory", "Pack"],
        "Garden": ["Kit", "Set", "Tool", "System"],
        "Office Supplies": ["Set", "Pack", "Organizer", "Kit"],
    }

    # Build reverse lookup: subcategory_id → parent category name
    sub_to_parent: dict[int, str] = {}
    for parent_name, subs in CATEGORY_TREE.items():
        for sub in subs:
            sub_to_parent[category_ids[sub]] = parent_name

    rows: list[tuple] = []
    for i in range(NUM_PRODUCTS):
        cat_id = random.choice(subcategory_ids)
        parent = sub_to_parent.get(cat_id, "Electronics")
        noun_list = nouns.get(parent, ["Item"])

        name = f"{random.choice(adjectives)} {random.choice(noun_list)} {i + 1:03d}"
        brand = random.choice(BRANDS)
        price = round(random.uniform(9.99, 499.99), 2)
        cost = round(price * random.uniform(0.30, 0.75), 2)
        stock = random.randint(0, 500)
        is_active = 1 if random.random() < 0.90 else 0
        created = _random_date(date(2023, 1, 1), date(2026, 6, 30))

        rows.append((name, cat_id, brand, price, cost, stock, is_active, created.isoformat()))

    cur.executemany(
        "INSERT INTO products (product_name, category_id, brand, price, cost, "
        "stock_quantity, is_active, created_date) VALUES (?,?,?,?,?,?,?,?)",
        rows,
    )
    print(f"  [+] {len(rows)} products")


def _generate_orders_and_items(cur: sqlite3.Cursor) -> None:
    """Insert orders and order_items."""
    # Fetch product info for pricing
    cur.execute("SELECT product_id, price FROM products")
    products = cur.fetchall()
    product_prices = {pid: price for pid, price in products}
    product_ids = list(product_prices.keys())

    customer_ids = list(range(1, NUM_CUSTOMERS + 1))

    order_rows: list[tuple] = []
    item_rows: list[tuple] = []

    total_days = (ORDER_DATE_END - ORDER_DATE_START).days

    for order_idx in range(NUM_ORDERS):
        customer_id = random.choice(customer_ids)
        order_date = ORDER_DATE_START + timedelta(
            days=random.randint(0, total_days),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59),
        )
        status = random.choices(ORDER_STATUSES, weights=STATUS_WEIGHTS, k=1)[0]

        # Delivery date logic
        delivery_date = None
        if status == "Delivered":
            delivery_date = order_date + timedelta(days=random.randint(2, 14))
        elif status == "Returned":
            delivery_date = order_date + timedelta(days=random.randint(2, 10))

        payment = random.choices(PAYMENT_METHODS, weights=PAYMENT_WEIGHTS, k=1)[0]

        # Generate 1-5 items per order
        num_items = random.choices([1, 2, 3, 4, 5], weights=[0.30, 0.35, 0.20, 0.10, 0.05], k=1)[0]
        chosen_products = random.sample(product_ids, min(num_items, len(product_ids)))

        order_total = 0.0
        order_item_rows: list[tuple] = []

        for pid in chosen_products:
            qty = random.choices([1, 2, 3, 4, 5], weights=[0.50, 0.25, 0.15, 0.07, 0.03], k=1)[0]
            unit_price = product_prices[pid]
            subtotal = round(unit_price * qty, 2)
            order_total += subtotal
            order_item_rows.append((pid, qty, unit_price, subtotal))

        # Discount (20% chance, 5-25% off)
        discount = 0.0
        if random.random() < 0.20:
            discount = round(order_total * random.uniform(0.05, 0.25), 2)

        final_total = round(order_total - discount, 2)

        order_dt_str = order_date.strftime("%Y-%m-%d %H:%M:%S")
        delivery_dt_str = delivery_date.strftime("%Y-%m-%d %H:%M:%S") if delivery_date else None

        order_rows.append((
            customer_id, order_dt_str, delivery_dt_str,
            status, final_total, discount, payment,
        ))

        # We'll need the order_id after insert — batch insert then back-fill
        for pid, qty, up, st in order_item_rows:
            item_rows.append((order_idx, pid, qty, up, st))  # order_idx as placeholder

    # Insert orders one batch, get IDs
    cur.executemany(
        "INSERT INTO orders (customer_id, order_date, delivery_date, status, "
        "total_amount, discount_amount, payment_method) VALUES (?,?,?,?,?,?,?)",
        order_rows,
    )

    # Retrieve order IDs (they start from 1 and are sequential with AUTOINCREMENT)
    cur.execute("SELECT MIN(order_id), MAX(order_id) FROM orders")
    min_id, max_id = cur.fetchone()
    order_id_offset = min_id  # should be 1

    # Fix item rows with real order_ids
    fixed_items: list[tuple] = []
    for order_idx, pid, qty, up, st in item_rows:
        real_order_id = order_idx + order_id_offset
        fixed_items.append((real_order_id, pid, qty, up, st))

    cur.executemany(
        "INSERT INTO order_items (order_id, product_id, quantity, unit_price, subtotal) "
        "VALUES (?,?,?,?,?)",
        fixed_items,
    )
    print(f"  [+] {len(order_rows)} orders")
    print(f"  [+] {len(fixed_items)} order items")


def _generate_reviews(cur: sqlite3.Cursor) -> None:
    """Insert review rows."""
    cur.execute("SELECT product_id FROM products")
    product_ids = [row[0] for row in cur.fetchall()]

    customer_ids = list(range(1, NUM_CUSTOMERS + 1))

    rows: list[tuple] = []
    seen: set[tuple[int, int]] = set()  # (product_id, customer_id) uniqueness

    for _ in range(NUM_REVIEWS):
        pid = random.choice(product_ids)
        cid = random.choice(customer_ids)

        # Avoid duplicate reviews from same customer on same product
        key = (pid, cid)
        attempts = 0
        while key in seen and attempts < 10:
            pid = random.choice(product_ids)
            cid = random.choice(customer_ids)
            key = (pid, cid)
            attempts += 1
        seen.add(key)

        rating = random.choices([1, 2, 3, 4, 5], weights=[0.05, 0.10, 0.20, 0.35, 0.30], k=1)[0]
        text = random.choice(REVIEW_TEMPLATES)
        review_date = _random_date(date(2024, 1, 1), date(2026, 9, 30))

        rows.append((pid, cid, rating, text, review_date.isoformat()))

    cur.executemany(
        "INSERT INTO reviews (product_id, customer_id, rating, review_text, review_date) "
        "VALUES (?,?,?,?,?)",
        rows,
    )
    print(f"  [+] {len(rows)} reviews")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def setup_database(db_path: Path | None = None) -> Path:
    """Create and populate the e-commerce database.

    Args:
        db_path: Override the default database path.

    Returns:
        The path to the created database file.
    """
    db_path = db_path or DATABASE_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Setting up database at {db_path} ...")

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA foreign_keys=ON;")

    # Create tables
    print("\nCreating tables ...")
    cur.executescript(DDL_STATEMENTS)

    # Populate data
    print("\nGenerating data ...")
    _generate_customers(cur)
    category_ids = _generate_categories(cur)
    _generate_products(cur, category_ids)
    _generate_orders_and_items(cur)
    _generate_reviews(cur)

    # Create indexes
    print("\nCreating indexes ...")
    cur.executescript(INDEX_STATEMENTS)

    conn.commit()

    # Print summary
    print("\n" + "=" * 50)
    print("Database Summary")
    print("=" * 50)
    for table in ["customers", "categories", "products", "orders", "order_items", "reviews"]:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        count = cur.fetchone()[0]
        print(f"  {table:20s} -> {count:>7,} rows")

    cur.execute("SELECT ROUND(SUM(total_amount), 2) FROM orders WHERE status NOT IN ('Cancelled', 'Returned')")
    total_revenue = cur.fetchone()[0]
    print(f"\n  Total revenue (excl. cancelled/returned): ${total_revenue:,.2f}")

    cur.execute("SELECT MIN(order_date), MAX(order_date) FROM orders")
    min_date, max_date = cur.fetchone()
    print(f"  Order date range: {min_date[:10]} -> {max_date[:10]}")

    file_size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"  Database file size: {file_size_mb:.2f} MB")
    print("=" * 50)

    conn.close()
    return db_path


if __name__ == "__main__":
    setup_database()
