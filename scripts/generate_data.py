"""
scripts/generate_data.py
Generates realistic synthetic datasets:
  - data/house_prices.csv      (300 rows, 5 columns)
  - data/supermarket_sales.csv (2000 rows, 5 columns)

Run: python scripts/generate_data.py
"""
import os
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

os.makedirs("data", exist_ok=True)

# ──────────────────────────────────────────────
# 1. House Prices (300 rows, 5 columns)
#    Columns: area, bedrooms, age, location, price
# ──────────────────────────────────────────────
LOCATIONS = {
    "South Mumbai":   95_000,
    "Bandra West":    75_000,
    "Powai":          52_000,
    "Andheri East":   42_000,
    "Thane":          30_000,
    "Navi Mumbai":    27_000,
    "Vasai":          18_000,
}

def generate_house_prices(n=300, path="data/house_prices.csv"):
    rows = []
    for _ in range(n):
        loc   = random.choice(list(LOCATIONS.keys()))
        area  = round(random.uniform(400, 3000), 1)       # sq ft
        beds  = random.choice([1, 1, 2, 2, 2, 3, 3, 4])
        age   = random.randint(0, 30)                      # years

        base       = LOCATIONS[loc] * area
        age_factor = max(0.7, 1 - age * 0.008)
        bed_bonus  = beds * 300_000
        noise      = np.random.normal(1.0, 0.08)

        price = round((base * age_factor + bed_bonus) * noise / 100_000) * 100_000
        price = max(1_500_000, price)

        rows.append({
            "area":      area,
            "bedrooms":  beds,
            "age":       age,
            "location":  loc,
            "price":     int(price),
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ {os.path.basename(path)} — {len(df)} rows")
    print(f"   Price range: ₹{df.price.min():,} – ₹{df.price.max():,}")
    return df


# ──────────────────────────────────────────────
# 2. Supermarket Sales (2000 rows, 5 columns)
#    Columns: product_category, quantity, unit_price, branch, total_sales
# ──────────────────────────────────────────────
CATEGORIES = {
    "Electronics":      ("A", 1800, 3),
    "Fashion":          ("B",  800, 5),
    "Food & Beverages": ("C",  200, 8),
    "Health & Beauty":  ("A",  400, 4),
    "Home & Lifestyle": ("B",  600, 3),
    "Sports & Travel":  ("C",  700, 4),
}
BRANCHES = ["A", "B", "C"]

def generate_supermarket_sales(n=2000, path="data/supermarket_sales.csv"):
    rows = []
    for _ in range(n):
        cat = random.choice(list(CATEGORIES.keys()))
        _, base_price, max_qty = CATEGORIES[cat]
        branch     = random.choice(BRANCHES)
        quantity   = random.randint(1, max_qty)
        unit_price = round(base_price * np.random.uniform(0.85, 1.15), 2)
        total      = round(quantity * unit_price, 2)

        rows.append({
            "product_category": cat,
            "quantity":         quantity,
            "unit_price":       unit_price,
            "branch":           branch,
            "total_sales":      total,
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ {os.path.basename(path)} — {len(df)} rows")
    print(f"   Total revenue: ₹{df.total_sales.sum():,.2f}")
    return df


if __name__ == "__main__":
    generate_house_prices()
    generate_supermarket_sales()
    print("\n🎉 Both datasets generated in data/")
