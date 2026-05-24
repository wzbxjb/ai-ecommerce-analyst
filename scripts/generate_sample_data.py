"""Generate realistic synthetic e-commerce transaction data for demo purposes.

Output: sample-data/ecommerce_orders_sample.csv (~10,000 rows by default)
"""

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# --- Configuration ---
CATEGORIES = {
    "Electronics": {"avg_price": 450, "std": 200, "weight": 0.18},
    "Apparel": {"avg_price": 120, "std": 60, "weight": 0.22},
    "Home & Kitchen": {"avg_price": 180, "std": 90, "weight": 0.16},
    "Beauty & Personal Care": {"avg_price": 65, "std": 30, "weight": 0.10},
    "Sports & Outdoors": {"avg_price": 200, "std": 100, "weight": 0.08},
    "Books": {"avg_price": 35, "std": 15, "weight": 0.06},
    "Toys & Games": {"avg_price": 80, "std": 40, "weight": 0.05},
    "Food & Beverages": {"avg_price": 50, "std": 25, "weight": 0.07},
    "Office Supplies": {"avg_price": 45, "std": 20, "weight": 0.04},
    "Pet Supplies": {"avg_price": 110, "std": 55, "weight": 0.04},
}

CHANNELS = ["App", "Website", "Mini-Program", "Offline POS"]
REGIONS = ["East", "South", "North", "Central", "Southwest", "Northwest"]
PAYMENT_METHODS = ["WeChat Pay", "Alipay", "Credit Card", "Debit Card", "COD"]

SEED_CUSTOMERS = 2000  # Unique customer IDs


def generate_orders(n_rows: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic e-commerce order data."""
    random.seed(seed)
    rng = random.Random(seed)

    # Generate customer pool
    customer_ids = [f"CUST{str(i).zfill(6)}" for i in range(1, SEED_CUSTOMERS + 1)]

    # Customer acquisition dates (spread over 2 years)
    base_date = datetime(2026, 1, 1)
    cust_acquired = {
        cid: base_date - timedelta(days=rng.randint(1, 730)) for cid in customer_ids
    }

    orders = []
    for i in range(n_rows):
        customer_id = rng.choice(customer_ids)
        acquired = cust_acquired[customer_id]

        # Order date: between acquisition date and now (2026-05)
        max_days = (base_date + timedelta(days=150) - acquired).days
        order_date = acquired + timedelta(days=rng.randint(0, max(max_days, 1)))

        # Category
        cat_name = rng.choices(
            list(CATEGORIES.keys()),
            weights=[c["weight"] for c in CATEGORIES.values()],
        )[0]
        cat_config = CATEGORIES[cat_name]
        unit_price = max(5, round(rng.gauss(cat_config["avg_price"], cat_config["std"]), 2))
        quantity = rng.choices([1, 2, 3, 4, 5], weights=[0.50, 0.25, 0.12, 0.08, 0.05])[0]

        # Occasional bulk orders (B2B)
        if rng.random() < 0.01:
            quantity = rng.randint(10, 100)

        amount = round(unit_price * quantity, 2)

        # Channel & Region
        channel = rng.choice(CHANNELS)
        region = rng.choice(REGIONS)

        orders.append(
            {
                "order_id": f"ORD{str(i+1).zfill(8)}",
                "customer_id": customer_id,
                "order_date": order_date.strftime("%Y-%m-%d"),
                "category": cat_name,
                "product_name": f"{cat_name} Product-{rng.randint(1, 50)}",
                "unit_price": unit_price,
                "quantity": quantity,
                "amount": amount,
                "channel": channel,
                "region": region,
                "payment_method": rng.choice(PAYMENT_METHODS),
            }
        )

    df = pd.DataFrame(orders)

    # Sort by date for realism
    df = df.sort_values("order_date").reset_index(drop=True)
    # Re-generate order IDs after sort
    df["order_id"] = [f"ORD{str(i+1).zfill(8)}" for i in range(len(df))]

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic e-commerce data")
    parser.add_argument("--rows", type=int, default=10_000, help="Number of rows (default: 10000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default=None, help="Output path")
    args = parser.parse_args()

    output = args.output or str(
        Path(__file__).parent.parent / "sample-data" / "ecommerce_orders_sample.csv"
    )

    print(f"Generating {args.rows:,} rows of synthetic e-commerce data...")
    df = generate_orders(n_rows=args.rows, seed=args.seed)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, encoding="utf-8")

    print(f"Saved: {output}")
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Categories: {df['category'].nunique()}")
    print(f"  Customers: {df['customer_id'].nunique()}")
    print(f"  Date range: {df['order_date'].min()} ~ {df['order_date'].max()}")
    print(f"  Total revenue: ¥{df['amount'].sum():,.2f}")
    print(f"  Avg order value: ¥{df['amount'].mean():.2f}")


if __name__ == "__main__":
    main()
