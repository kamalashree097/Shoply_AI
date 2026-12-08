"""
Synthetic E-Commerce Dataset Generator for ShoplyAI (LuminaryBazaar Analytics).
Generates a realistic multi-category e-commerce transaction & cart-event dataset
with intentional raw-data imperfections so the preprocessing pipeline can clean them.
"""

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

SEED = 42


PRODUCTS = [
    # Smartphones & Electronics
    ("P101", "iPhone 15 Pro Max", "Smartphones & Electronics", 963.0, "apple smartphone flagship 5g titanium camera pro"),
    ("P102", "iPhone 14 Pro Max", "Smartphones & Electronics", 695.0, "apple smartphone oled pro camera 5g"),
    ("P103", "iPhone 13", "Smartphones & Electronics", 789.0, "apple smartphone ios dual-camera everyday"),
    ("P104", "Samsung Galaxy S24 Ultra", "Smartphones & Electronics", 920.0, "samsung android flagship stylus ai camera 5g"),
    ("P105", "MacBook Air M3", "Smartphones & Electronics", 1149.0, "apple laptop ultrabook silicon portable work"),
    ("P106", "iPad Air 11-inch", "Smartphones & Electronics", 599.0, "apple tablet stylus portable creative display"),
    # Wearables & Audio
    ("P201", "AirPods Pro (2nd Gen)", "Wearables & Audio", 229.0, "apple wireless earbuds anc spatial audio bluetooth"),
    ("P202", "Sony WH-1000XM5", "Wearables & Audio", 348.0, "sony over-ear headphones noise cancelling wireless audio"),
    ("P203", "Apple Watch Series 9", "Wearables & Audio", 399.0, "apple smartwatch fitness health tracker wearable"),
    ("P204", "Garmin Venu 3", "Wearables & Audio", 419.0, "garmin smartwatch gps sports fitness battery"),
    # Fashion & Apparel
    ("P301", "Minimalist Trench Coat", "Fashion & Apparel", 185.0, "outerwear coat minimalist cotton fashion classic"),
    ("P302", "Merino Wool Crewneck", "Fashion & Apparel", 115.0, "sweater wool knitwear winter warm fashion"),
    ("P303", "Urban Leather Crossbody", "Fashion & Apparel", 145.0, "bag leather crossbody accessory travel everyday"),
    ("P304", "CloudStride Running Sneakers", "Fashion & Apparel", 132.0, "shoes sneakers running athletic comfort breathable"),
    # Home & Living
    ("P401", "Smart Espresso Brewer", "Home & Living", 279.0, "coffee maker espresso kitchen smart appliance"),
    ("P402", "Nordic Ceramic Lamp", "Home & Living", 89.0, "lighting lamp decor ceramic bedroom ambient"),
    ("P403", "AirPure HEPA Purifier", "Home & Living", 199.0, "air purifier home smart filter wellness"),
    ("P404", "Weighted Linen Throw", "Home & Living", 74.0, "blanket linen bedding cozy living decor"),
    # Beauty & Personal Care
    ("P501", "HydraGlow Vitamin C Serum", "Beauty & Personal Care", 54.0, "skincare serum vitamin-c brightening glow"),
    ("P502", "Sonic Facial Cleanser", "Beauty & Personal Care", 95.0, "skincare device sonic waterproof beauty"),
    ("P503", "Botanical Hair Repair Oil", "Beauty & Personal Care", 42.0, "haircare oil botanical repair shine"),
]

COUNTRIES = [
    ("India", 0.25),
    ("Switzerland", 0.20),
    ("United States", 0.19),
    ("Australia", 0.14),
    ("United Kingdom", 0.12),
    ("Germany", 0.10),
]

GENDERS = [("Male", 0.42), ("Female", 0.38), ("Others", 0.20)]

PAYMENT_METHODS = ["Credit Card", "Apple Pay", "PayPal", "Debit Card", "Shop Pay"]

FIRST_NAMES = [
    "Emma", "Liam", "Olivia", "Noah", "Ava", "Ethan", "Sophia", "Mason",
    "Isabella", "Lucas", "Mia", "James", "Charlotte", "Benjamin", "Amelia",
    "Elijah", "Harper", "Daniel", "Evelyn", "Henry", "Aria", "Sebastian",
]
LAST_NAMES = [
    "Smith", "Johnson", "Muller", "Brown", "Taylor", "Wilson", "Anderson",
    "Clark", "Walker", "Hall", "Allen", "Young", "King", "Wright", "Scott",
]


def generate_raw_dataset(output_path: str = "data/raw_ecommerce_data.csv", n_customers: int = 620) -> pd.DataFrame:
    random.seed(SEED)
    np.random.seed(SEED)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Create customer profiles with latent persona tendencies
    personas = ["vip", "loyal", "promising", "at_risk"]
    persona_weights = [0.18, 0.34, 0.28, 0.20]

    country_names = [c[0] for c in COUNTRIES]
    country_probs = [c[1] for c in COUNTRIES]
    gender_names = [g[0] for g in GENDERS]
    gender_probs = [g[1] for g in GENDERS]

    customers = []
    for cid in range(1001, 1001 + n_customers):
        persona = np.random.choice(personas, p=persona_weights)
        gender = np.random.choice(gender_names, p=gender_probs)
        country = np.random.choice(country_names, p=country_probs)
        age = int(np.clip(np.random.normal(33, 9), 18, 68))
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        # Assign preferred categories per customer for realistic recommendation structure
        preferred_cat = random.choice([
            "Smartphones & Electronics",
            "Wearables & Audio",
            "Fashion & Apparel",
            "Home & Living",
            "Beauty & Personal Care",
        ])
        customers.append({
            "customer_id": f"CUST-{cid}",
            "customer_name": name,
            "gender": gender,
            "age": age,
            "country": country,
            "persona": persona,
            "preferred_cat": preferred_cat,
        })

    # 17 complete months of transactions (2025-07-01 to 2026-11-30) for clean monthly trends + forecasting
    start_date = datetime(2025, 7, 1)
    end_date = datetime(2026, 11, 30)
    total_days = (end_date - start_date).days

    records = []
    order_seq = 566590

    for cust in customers:
        persona = cust["persona"]
        if persona == "vip":
            n_orders = np.random.randint(6, 13)
            max_days_ago = 60
        elif persona == "loyal":
            n_orders = np.random.randint(4, 8)
            max_days_ago = 120
        elif persona == "promising":
            n_orders = np.random.randint(2, 5)
            max_days_ago = 90
        else:  # at_risk
            n_orders = np.random.randint(1, 3)
            max_days_ago = total_days

        # Sample dates with upward trend + Q4 holiday seasonality
        cust_dates = []
        for idx in range(n_orders):
            if persona == "at_risk":
                day_offset = random.randint(0, max(120, total_days - 130))
            elif idx == n_orders - 1:
                day_offset = random.randint(max(0, total_days - max_days_ago), total_days)
            else:
                # Bias slightly toward later months for organic growth trend
                u = np.random.beta(1.55, 1.05)
                day_offset = int(u * total_days)
            dt = start_date + timedelta(days=day_offset)
            cust_dates.append(dt)

        cust_dates.sort()

        for order_idx, dt in enumerate(cust_dates):
            order_seq += random.randint(1, 7)

            # 65% chance to pick from preferred category (enables strong collaborative/content signal)
            if random.random() < 0.65:
                candidates = [p for p in PRODUCTS if p[2] == cust["preferred_cat"]]
            else:
                candidates = PRODUCTS

            prod = random.choice(candidates)
            pid, pname, cat, base_price, tags = prod

            qty = int(np.random.choice([1, 2, 3], p=[0.74, 0.19, 0.07]))
            if persona == "vip" and random.random() < 0.35:
                qty = max(qty, 2)

            # Seasonal holiday boost in Nov/Dec
            discount_pct = float(np.random.choice([0, 5, 10, 15, 20], p=[0.45, 0.20, 0.18, 0.12, 0.05]))
            if dt.month in (11, 12):
                discount_pct = max(discount_pct, 10.0)

            unit_price = round(base_price * (1 + np.random.uniform(-0.03, 0.03)), 2)
            total_amount = round(unit_price * qty * (1 - discount_pct / 100.0), 2)

            # Cart funnel metrics
            add_to_cart_events = qty + random.randint(0, 2)
            status_roll = random.random()
            if status_roll < 0.80:
                order_status = "Completed"
            elif status_roll < 0.93:
                order_status = "Cart Abandoned"
            else:
                order_status = "Returned"

            customer_type = "New" if order_idx == 0 else "Repeated"
            rating = round(float(np.clip(np.random.normal(4.35, 0.55), 1.0, 5.0)), 1)

            records.append({
                "order_id": str(order_seq),
                "order_date": dt.strftime("%Y-%m-%d"),
                "customer_id": cust["customer_id"],
                "customer_name": cust["customer_name"],
                "gender": cust["gender"],
                "age": float(cust["age"]),
                "country": cust["country"],
                "customer_type": customer_type,
                "product_id": pid,
                "product_name": pname,
                "category": cat,
                "product_tags": tags,
                "unit_price": unit_price,
                "quantity": qty,
                "discount_pct": discount_pct,
                "total_amount": total_amount,
                "add_to_cart_events": add_to_cart_events,
                "order_status": order_status,
                "rating": rating,
                "payment_method": random.choice(PAYMENT_METHODS),
            })

    df = pd.DataFrame(records)

    # Inject realistic raw imperfections for Step 2 preprocessing demonstration
    rng = np.random.default_rng(SEED)
    miss_age_idx = rng.choice(df.index, size=int(0.02 * len(df)), replace=False)
    miss_rating_idx = rng.choice(df.index, size=int(0.03 * len(df)), replace=False)
    df.loc[miss_age_idx, "age"] = np.nan
    df.loc[miss_rating_idx, "rating"] = np.nan

    # Add slight whitespace casing noise to a small slice of countries
    noise_idx = rng.choice(df.index, size=15, replace=False)
    df.loc[noise_idx, "country"] = df.loc[noise_idx, "country"].str.lower() + " "

    # Append 12 duplicate rows
    dups = df.sample(n=12, random_state=SEED)
    df = pd.concat([df, dups], ignore_index=True)

    df.to_csv(output_path, index=False)
    print(f"Generated raw dataset: {output_path} ({len(df)} rows, {df['customer_id'].nunique()} customers)")
    return df


if __name__ == "__main__":
    generate_raw_dataset()
