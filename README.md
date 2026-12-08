# ShoplyAI – AI-Powered E-Commerce Trends and Customer Behaviour Analysis

## 1. Project Overview

ShoplyAI is an AI-powered e-commerce analytics application designed to analyse customer purchasing behaviour, identify product trends, and predict future sales using Machine Learning techniques.

The system provides valuable business insights through an interactive dashboard, helping businesses understand customer preferences, improve product recommendations, and make data-driven decisions.

## 2. Project Objectives

- Analyse e-commerce sales trends.
- Understand customer purchasing behaviour.
- Identify popular products and categories.
- Perform customer segmentation using K-Means Clustering.
- Develop a product recommendation system.
- Predict future sales using Machine Learning.
- Present analytical insights through an interactive dashboard.

## 3. Key Features

### Sales Analytics
- Monthly sales and revenue analysis.
- Order and transaction analysis.
- Identification of top-selling products.

### Customer Segmentation
- Analyse customer purchasing patterns.
- Group customers using K-Means Clustering.
- Identify different customer segments based on purchasing behaviour.

### Product Recommendation
- Recommend related products based on customer purchasing patterns.
- Identify frequently purchased products.

### Sales Forecasting
- Analyse historical sales data.
- Predict future sales trends using Linear Regression.

### Interactive Dashboard
- Display sales performance and customer insights.
- Present analytical results using charts and visualizations.

## 4. Technologies Used

- Programming Language: Python
- Framework: Streamlit
- Data Processing: Pandas, NumPy
- Machine Learning: Scikit-learn
- Data Visualization: Matplotlib, Seaborn, Plotly

## 5. Dataset

The project uses the Online Retail Dataset from the UCI Machine Learning Repository.

Dataset Link:
https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx

The dataset contains historical retail transaction records used for customer behaviour analysis, product recommendations, and sales forecasting.

## 6. Project Structure

```text
ShoplyAI/
│
├── dataset/
├── models/
├── pages/
│   ├── 1_Sales_Analytics.py
│   ├── 2_Customer_Analysis.py
│   ├── 3_Product_Recommendations.py
│   └── 4_Sales_Forecasting.py
│
├── app.py
├── utils.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

### Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Navigate to the Project Directory

```bash
cd ShoplyAI
```

### Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

## 8. Future Enhancements

- Personalized AI-based product recommendations.
- Customer purchase prediction.
- Advanced sales forecasting.
- Smart inventory management.
- AI-powered business analytics assistant.

## 9. Project Domain

Artificial Intelligence, Machine Learning, Data Analytics, and E-Commerce.

## 10. Conclusion

ShoplyAI transforms historical e-commerce transaction data into meaningful business insights. By integrating data analytics, machine learning, customer segmentation, and product recommendation techniques, the application supports better business decisions and improved customer experiences.
