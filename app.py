"""
FastAPI Backend for ShoplyAI (AI-Powered E-Commerce Trends & Customer Behaviour Analysis).
Serves the interactive LuminaryBazaar-inspired dashboard and live ML endpoints.
"""

import os
from datetime import datetime
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml_pipeline import AI_TRENDS_RESEARCH, CLEAN_PATH, EcommerceMLPipeline

app = FastAPI(title="ShoplyAI Analytics API", version="1.0.0")

# Initialize ML Pipeline on startup
pipeline = EcommerceMLPipeline()
pipeline.run_all(n_clusters=4, forecast_horizon=6, save_charts=True)

os.makedirs("static", exist_ok=True)
os.makedirs("outputs/charts", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/charts", StaticFiles(directory="outputs/charts"), name="charts")


class NewOrderRequest(BaseModel):
    customer_name: str = Field(..., min_length=2, max_length=80)
    country: str = Field(..., min_length=2, max_length=50)
    gender: str = Field("Female")
    product_id: str = Field(...)
    quantity: int = Field(1, ge=1, le=20)
    discount_pct: float = Field(0.0, ge=0.0, le=50.0)
    payment_method: str = Field("Credit Card")


@app.get("/", response_class=HTMLResponse)
def serve_home():
    index_path = os.path.join("static", "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h1>ShoplyAI Dashboard Loading...</h1>")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/overview")
def api_overview(period: str = Query("yearly", pattern="^(weekly|monthly|yearly)$")):
    return pipeline.get_overview(period=period)


@app.get("/api/trends")
def api_trends():
    return {"trends": AI_TRENDS_RESEARCH}


@app.get("/api/products")
def api_products():
    return pipeline.get_products_payload()


@app.get("/api/orders")
def api_orders(
    search: str = "",
    status: str = "",
    category: str = "",
    limit: int = Query(60, ge=1, le=500),
):
    df = pipeline.df.sort_values("order_date", ascending=False).copy()
    if status and status != "All":
        df = df[df["order_status"] == status]
    if category and category != "All":
        df = df[df["category"] == category]
    if search.strip():
        q = search.strip().lower()
        mask = (
            df["order_id"].astype(str).str.lower().str.contains(q, na=False)
            | df["product_name"].str.lower().str.contains(q, na=False)
            | df["customer_name"].str.lower().str.contains(q, na=False)
            | df["country"].str.lower().str.contains(q, na=False)
        )
        df = df[mask]

    total_matching = int(len(df))
    rows = []
    for _, row in df.head(limit).iterrows():
        rows.append({
            "order_id": str(row["order_id"]),
            "order_date": row["order_date"].strftime("%d/%m/%Y"),
            "customer_id": row["customer_id"],
            "customer_name": row["customer_name"],
            "country": row["country"],
            "gender": row["gender"],
            "customer_type": row["customer_type"],
            "product_id": row["product_id"],
            "product_name": row["product_name"],
            "category": row["category"],
            "quantity": int(row["quantity"]),
            "unit_price": float(row["unit_price"]),
            "discount_pct": float(row["discount_pct"]),
            "total_amount": float(row["total_amount"]),
            "order_status": row["order_status"],
            "rating": float(row["rating"]),
            "payment_method": row["payment_method"],
        })
    return {"total": total_matching, "orders": rows}


@app.post("/api/orders")
def api_create_order(payload: NewOrderRequest):
    prod_match = pipeline.products_df[pipeline.products_df["product_id"] == payload.product_id]
    if prod_match.empty:
        raise HTTPException(status_code=404, detail="Product not found")

    prod = prod_match.iloc[0]
    now = datetime.now()
    # Keep within dataset timeline or current date
    order_dt = pd.Timestamp(now.strftime("%Y-%m-%d"))
    unit_price = float(prod["avg_price"])
    total_amount = round(unit_price * payload.quantity * (1.0 - payload.discount_pct / 100.0), 2)
    new_oid = str(int(pipeline.df["order_id"].astype(int).max()) + 1)

    new_row = {
        "order_id": new_oid,
        "order_date": order_dt,
        "customer_id": f"CUST-{9000 + len(pipeline.df) % 900}",
        "customer_name": payload.customer_name.strip(),
        "gender": payload.gender if payload.gender in ("Male", "Female", "Others") else "Others",
        "age": 31,
        "country": payload.country.strip().title(),
        "customer_type": "New",
        "product_id": prod["product_id"],
        "product_name": prod["product_name"],
        "category": prod["category"],
        "product_tags": prod["product_tags"],
        "unit_price": unit_price,
        "quantity": payload.quantity,
        "discount_pct": payload.discount_pct,
        "total_amount": total_amount,
        "add_to_cart_events": payload.quantity,
        "order_status": "Completed",
        "rating": 4.8,
        "payment_method": payload.payment_method,
        "year_month": order_dt.to_period("M").strftime("%Y-%m"),
        "month_num": order_dt.month,
        "month_label": order_dt.strftime("%b"),
        "day_of_week": order_dt.day_name(),
    }

    pipeline.df = pd.concat([pipeline.df, pd.DataFrame([new_row])], ignore_index=True)
    pipeline.completed_df = pipeline.df[pipeline.df["order_status"] == "Completed"].copy()
    pipeline.df.to_csv(CLEAN_PATH, index=False)
    pipeline.build_product_catalog()
    pipeline.build_recommender()
    pipeline.run_sales_forecast(horizon=6)

    return {
        "status": "created",
        "order": {
            "order_id": new_oid,
            "product_name": prod["product_name"],
            "total_amount": total_amount,
            "order_date": order_dt.strftime("%d/%m/%Y"),
        },
    }


@app.get("/api/recommendations")
def api_recommendations(
    mode: str = Query("product", pattern="^(product|customer)$"),
    target_id: Optional[str] = None,
    top_n: int = Query(5, ge=1, le=10),
):
    if mode == "customer":
        cid = target_id or pipeline.rfm_df.sort_values("monetary", ascending=False).iloc[0]["customer_id"]
        return pipeline.recommend_for_customer(cid, top_n=top_n)
    pid = target_id or "P101"
    return pipeline.recommend_for_product(pid, top_n=top_n)


@app.get("/api/segments")
def api_segments(k: int = Query(4, ge=2, le=6)):
    if k != pipeline.n_clusters:
        pipeline.run_kmeans_segmentation(n_clusters=k)
    return pipeline.get_segments_payload()


@app.get("/api/forecast")
def api_forecast(horizon: int = Query(6, ge=3, le=12)):
    return pipeline.run_sales_forecast(horizon=horizon)


@app.get("/api/sales-analytics")
def api_sales_analytics():
    return pipeline.get_sales_analytics()


@app.get("/api/churn")
def api_churn():
    return pipeline.get_churn_prediction()


@app.get("/api/basket")
def api_basket():
    return pipeline.get_basket_analysis()


@app.get("/api/inventory")
def api_inventory():
    return pipeline.get_inventory_intelligence()


@app.post("/api/inventory/restock")
def api_inventory_restock(product_id: str = Query(...), units: int = Query(25, ge=5, le=200)):
    return pipeline.restock_product(product_id=product_id, add_units=units)


@app.get("/api/insights")
def api_insights():
    return pipeline.get_business_insights()


@app.post("/api/retrain")
def api_retrain(k: int = Query(4, ge=2, le=6), horizon: int = Query(6, ge=3, le=12)):
    summary = pipeline.run_all(n_clusters=k, forecast_horizon=horizon, save_charts=True)
    return {
        "status": "retrained",
        "k": k,
        "horizon": horizon,
        "silhouette_score": summary["segments"]["silhouette_score"],
        "projected_growth_pct": summary["forecast"]["projected_growth_pct"],
    }


@app.get("/api/report")
def api_report():
    return {
        "preprocessing": pipeline.preprocessing_stats,
        "ai_trends": AI_TRENDS_RESEARCH,
        "segments_summary": pipeline.get_segments_payload()["segments"],
        "silhouette_score": pipeline.silhouette_avg,
        "forecast_models": pipeline.forecast_payload.get("models", []),
        "projected_growth_pct": pipeline.forecast_payload.get("projected_growth_pct", 0),
        "top_categories": pipeline.get_products_payload()["categories"],
        "charts": [
            {"title": "Popular Categories by Revenue", "url": "/charts/01_popular_categories.png"},
            {"title": "Top 8 Performing Products", "url": "/charts/02_top_products.png"},
            {"title": "K-Means Customer Segmentation", "url": "/charts/03_kmeans_segments.png"},
            {"title": "ML Sales Trend Forecast", "url": "/charts/04_sales_forecast.png"},
        ],
    }


@app.get("/api/download/dataset")
def download_dataset():
    return FileResponse(CLEAN_PATH, media_type="text/csv", filename="shoplyai_cleaned_ecommerce_dataset.csv")


@app.get("/api/download/notebook")
def download_notebook():
    nb_path = "ShoplyAI_Ecommerce_Analysis.ipynb"
    if not os.path.exists(nb_path):
        raise HTTPException(status_code=404, detail="Notebook not generated yet")
    return FileResponse(nb_path, media_type="application/x-ipynb+json", filename=nb_path)


@app.get("/api/download/report")
def download_report():
    rep_path = "PROJECT_REPORT.md"
    if not os.path.exists(rep_path):
        raise HTTPException(status_code=404, detail="Report not generated yet")
    return FileResponse(rep_path, media_type="text/markdown", filename=rep_path)
