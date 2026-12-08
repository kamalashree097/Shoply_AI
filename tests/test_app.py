"""End-to-end verification tests for all 10 ShoplyAI dashboard modules."""

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_home_html_has_all_10_pages():
    res = client.get("/")
    assert res.status_code == 200
    for label in [
        "Overview",
        "Sales Analytics",
        "Customer Analysis",
        "Product Analysis",
        "AI Recommendations",
        "Churn Prediction",
        "Basket Analysis",
        "Sales Forecasting",
        "Inventory Intelligence",
        "Business Insights",
    ]:
        assert label in res.text


def test_overview_and_sales_analytics():
    for period in ("weekly", "monthly", "yearly"):
        r = client.get(f"/api/overview?period={period}")
        assert r.status_code == 200
        data = r.json()
        assert "kpis" in data
        if period == "yearly":
            assert any(c["country"] == "India" for c in data["top_countries"])

    sa = client.get("/api/sales-analytics")
    assert sa.status_code == 200
    data = sa.json()
    assert len(data["monthly_trends"]) > 0
    assert len(data["payment_methods"]) > 0


def test_customer_and_product_and_recommendations():
    seg = client.get("/api/segments?k=4")
    assert seg.status_code == 200
    assert len(seg.json()["segments"]) == 4

    prod = client.get("/api/products")
    assert prod.status_code == 200
    assert len(prod.json()["products"]) >= 20

    rec1 = client.get("/api/recommendations?mode=product&target_id=P101&top_n=4")
    assert rec1.status_code == 200
    assert len(rec1.json()["recommendations"]) == 4

    rec2 = client.get("/api/recommendations?mode=customer&top_n=4")
    assert rec2.status_code == 200
    assert len(rec2.json()["recommendations"]) == 4


def test_churn_basket_forecast_inventory_insights():
    ch = client.get("/api/churn")
    assert ch.status_code == 200
    assert len(ch.json()["watchlist"]) > 0

    bk = client.get("/api/basket")
    assert bk.status_code == 200
    assert len(bk.json()["top_pairs"]) > 0

    fc = client.get("/api/forecast?horizon=6")
    assert fc.status_code == 200
    assert len(fc.json()["forecast"]) == 6

    inv = client.get("/api/inventory")
    assert inv.status_code == 200
    items = inv.json()["items"]
    assert len(items) > 0

    first_pid = items[0]["product_id"]
    first_stock = items[0]["current_stock"]
    rs = client.post(f"/api/inventory/restock?product_id={first_pid}&units=25")
    assert rs.status_code == 200
    assert rs.json()["new_stock"] == first_stock + 25

    ins = client.get("/api/insights")
    assert ins.status_code == 200
    assert len(ins.json()["insights"]) >= 5
