# Project Report: AI-Powered E-Commerce Trends & Customer Behaviour Analysis

**Project Name:** ShoplyAI (LuminaryBazaar Analytics Platform)  
**Tools & Stack:** Python 3.14, Pandas, NumPy, Scikit-learn, Matplotlib, FastAPI, Chart.js, Google Colab (`ShoplyAI_Ecommerce_Analysis.ipynb`)

---

## 1. Research on Current AI Trends in E-Commerce (2025–2026)
1. **Real-Time Hyper-Personalization:** Approximately 96% of online retailers deploy AI in some capacity. AI-powered recommendation engines drive 10%–30% of total store revenue and up to +40% personalization lift.
2. **Predictive Analytics & Margin Protection:** Machine learning models predict SKU-level seasonal demand, score customer churn risk via RFM velocity, and support dynamic promotions before high-value buyers disengage.
3. **Agentic Commerce & AI Shopping Assistants:** Shoppers engaging with conversational AI assistants convert at ~12.3% compared to ~3.1% for unassisted traffic.
4. **Multimodal Product Discovery:** Visual and semantic vector search increasingly replaces rigid keyword matching across modern product catalogs.

---

## 2. Dataset Collection & Preprocessing (`generate_dataset.py` & `ml_pipeline.py`)
- **Raw Dataset (`data/raw_ecommerce_data.csv`):** 2,908 transaction and cart-funnel records across 620 customers, 21 products, 5 categories, and 6 countries (`2025-07-04` to `2026-11-30`).
- **Preprocessing Steps Implemented:**
  - Removed **12 exact duplicate records**.
  - Normalized whitespace and title-casing on categorical attributes (`country`, `gender`, `category`, `order_status`).
  - Imputed **143 missing values** across `age` (median imputation) and `rating` (category-wise median imputation).
  - Parsed `order_date` into `year_month`, `month_num`, `month_label`, and `day_of_week`, and validated `total_amount`.
  - Separated **2,288 completed orders** from **393 abandoned carts** and **215 returns** into `data/cleaned_ecommerce_data.csv` (2,896 cleaned rows).

---

## 3. Customer Behaviour & Popular Categories / Products
- **Gender & Geographic Distribution:** Balanced multi-region demand led by Switzerland, United States, Australia, United Kingdom, Germany, and Canada, with Male (~42%), Female (~38%), and Others (~20%) buyer segments.
- **Behavioural Funnel:** Tracks New vs. Repeated customers monthly, cart-to-purchase conversion rates, and seasonal Q4 promotional lift.
- **Top Categories & Products:** `Smartphones & Electronics` (led by `iPhone 15 Pro Max`, `MacBook Air M3`, `Samsung Galaxy S24 Ultra`) and `Wearables & Audio` generate the highest net revenue, while `Beauty & Personal Care` and `Home & Living` drive repeat basket frequency.

---

## 4. Customer Segmentation via K-Means Clustering
- **Features:** Customer-level **RFM** metrics — Recency (days since last purchase), log-transformed Frequency (order count), and log-transformed Monetary spend — standardized via `StandardScaler`.
- **Model & Evaluation:** `KMeans(n_clusters=4, random_state=42)` achieved a **Silhouette Score of 0.3277**, separating buyers into actionable personas:
  1. **VIP Champions** (lowest recency, highest spend & frequency)
  2. **Loyal Regulars** (consistent repeat buyers)
  3. **Promising Buyers** (recent customers with growing order frequency)
  4. **At-Risk / Dormant** (high recency; ideal targets for win-back campaigns)

---

## 5. AI Product Recommendation Model
- **Architecture:** Hybrid recommender combining:
  - **Content-Based Filtering (45% weight):** `TfidfVectorizer` + Cosine Similarity over product title, category, and attribute tags.
  - **Item-Based Collaborative Filtering (55% weight):** Cosine Similarity over the customer-by-product purchase quantity matrix.
- Supports both **Product-to-Product ("Similar Items")** and **Customer-to-Product ("Personalized For You")** recommendations via `/api/recommendations`.

---

## 6. Future Sales Trend Prediction (ML)
- **Feature Engineering:** Monthly time index (`t`), Fourier seasonal terms (`sin(2πm/12)`, `cos(2πm/12)`), 1-month lag (`lag1`), and 3-month rolling revenue (`roll3`).
- **Models Evaluated:** `Ridge` Regression (trend + seasonality) and `RandomForestRegressor` (lag + rolling features) combined into a `62% Ridge + 38% Random Forest` ensemble.
- **Outcome:** Forecasts the next 6 months with confidence intervals and projects **+8.2% revenue growth** over the trailing 3-month baseline.

---

## 7. Interactive Dashboard & Visual Outputs
- **Live Web Application (`app.py`):** FastAPI + Chart.js dashboard featuring `Sales Analytics` (KPIs, Top Countries, Customers Stats spline, Buyer Stats donut, New Order table), `Dashboard` (AI Trends, K-Means Scatter, ML Forecast), `Order` (search + live order simulator), `Product` (category charts + live AI Recommendation Engine), and `Report` (Matplotlib figures + downloadable CSV/Colab/Report).
- **Static Matplotlib Charts (`outputs/charts/`):**
  - `01_popular_categories.png`
  - `02_top_products.png`
  - `03_kmeans_segments.png`
  - `04_sales_forecast.png`
