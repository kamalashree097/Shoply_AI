# ShoplyAI — AI-Powered E-Commerce Trends & Customer Behaviour Analysis

An end-to-end Python Data Science, Machine Learning, Google Colab, and interactive 10-page FastAPI Web Dashboard project.

## Run in VS Code
1. Unzip `shoplyAI_vscode.zip` and open the extracted folder in **VS Code** (`File -> Open Folder...`).
2. Open the VS Code Terminal (`Ctrl + ~`) and install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
3. Start the web dashboard (or press **F5** using the included `.vscode/launch.json`):
   ```bash
   python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   ```
4. Open `http://127.0.0.1:8000` in your browser.

## Included Files
- `app.py` — FastAPI server & API endpoints
- `ml_pipeline.py` — Data preprocessing, K-Means RFM, AI Recommendations, Churn, Basket, Forecasting, Inventory & Insights
- `generate_dataset.py` — E-commerce dataset generator
- `static/` — 10-page interactive dashboard UI (`index.html`, `styles.css`, `app.js`)
- `data/` — Raw & cleaned e-commerce CSV datasets
- `ShoplyAI_Ecommerce_Analysis.ipynb` — Google Colab notebook
- `outputs/charts/` — Exported Matplotlib charts
- `PROJECT_REPORT.md` — Brief project report
- `tests/test_app.py` — Automated verification tests
