# Project A: Retail Sales EDA and KPI Analysis

**Author:** Data Science Portfolio Project  
**Level:** Beginner  
**Tools:** Python, Pandas, Matplotlib, Seaborn, Google Colab  
**Dataset:** Small synthetic retail transaction dataset created in Python

## 1. Project objective

Analyse a small retail sales dataset to understand revenue, product performance, category performance, regional sales and customer purchase frequency. Calculate business KPIs, visualize patterns and provide practical business recommendations.

## 2. Dataset description

The dataset is created directly in the code below. No external file, Excel upload or download is required. It contains 20 sample transactions and these 8 original columns:

| Column | Description |
|---|---|
| `Order_ID` | Unique transaction/order identifier |
| `Date` | Transaction date |
| `Product` | Product purchased |
| `Category` | Product category |
| `Quantity` | Number of units purchased |
| `Price` | Price per unit |
| `Region` | Sales region |
| `Customer_ID` | Customer identifier |

A `Revenue` column is calculated as `Quantity × Price`.

**Dataset caveat:** This is a small synthetic teaching dataset, not real company data. It is suitable for learning Python and basic EDA, but it is too small to support broad market or forecasting conclusions.

## 3. Business KPIs

1. Total Revenue = sum of transaction revenue.
2. Total Orders = number of unique order IDs.
3. Total Units Sold = sum of quantity.
4. Unique Customers = number of unique customer IDs.
5. Average Order Value = total revenue / total orders.
6. Revenue per Customer = total revenue / unique customers.
7. Repeat Customer Rate = customers with more than one order / all customers × 100.
8. Average Items per Order = total units / total orders.

## 4. Complete Python code

Copy the entire code into Google Colab or save it as `retail_sales_eda.py`. Run it from top to bottom.

```python
# Project A: Retail Sales EDA and KPI Analysis
# Dataset is generated inside this script; no download/upload is needed.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Create the sample retail dataset
data = {
    "Order_ID": range(101, 121),
    "Date": [
        "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04",
        "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08",
        "2026-01-09", "2026-01-10", "2026-01-11", "2026-01-12",
        "2026-01-13", "2026-01-14", "2026-01-15", "2026-01-16",
        "2026-01-17", "2026-01-18", "2026-01-19", "2026-01-20"
    ],
    "Product": [
        "Laptop", "Mouse", "Keyboard", "Laptop", "Monitor",
        "Mouse", "Keyboard", "Laptop", "Monitor", "Mouse",
        "Laptop", "Keyboard", "Monitor", "Laptop", "Mouse",
        "Keyboard", "Laptop", "Monitor", "Mouse", "Laptop"
    ],
    "Category": [
        "Electronics", "Accessories", "Accessories", "Electronics",
        "Electronics", "Accessories", "Accessories", "Electronics",
        "Electronics", "Accessories", "Electronics", "Accessories",
        "Electronics", "Electronics", "Accessories", "Accessories",
        "Electronics", "Electronics", "Accessories", "Electronics"
    ],
    "Quantity": [2, 5, 3, 1, 2, 4, 2, 1, 3, 6, 2, 3, 1, 2, 5, 4, 1, 2, 3, 2],
    "Price": [
        50000, 500, 1200, 50000, 15000, 500, 1200, 50000,
        15000, 500, 50000, 1200, 15000, 50000, 500, 1200,
        50000, 15000, 500, 50000
    ],
    "Region": [
        "Hyderabad", "Chennai", "Bangalore", "Hyderabad", "Delhi",
        "Chennai", "Bangalore", "Delhi", "Hyderabad", "Chennai",
        "Bangalore", "Delhi", "Hyderabad", "Chennai", "Bangalore",
        "Delhi", "Hyderabad", "Chennai", "Bangalore", "Delhi"
    ],
    "Customer_ID": [1, 2, 3, 1, 4, 2, 5, 6, 4, 7, 3, 8, 9, 1, 7, 5, 6, 4, 2, 10]
}

df = pd.DataFrame(data)

# 2. Inspect the dataset
print("DATASET PREVIEW")
print(df.head())
print("\\nDataset shape:", df.shape)
print("\\nData types and non-null counts:")
df.info()
print("\\nMissing values:")
print(df.isnull().sum())
print("\\nDuplicate rows:", df.duplicated().sum())

# 3. Clean and prepare the data
df = df.drop_duplicates().copy()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df = df.dropna(subset=["Date", "Quantity", "Price"])
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()
df["Revenue"] = df["Quantity"] * df["Price"]
df["Month"] = df["Date"].dt.to_period("M").astype(str)
df["Weekday"] = df["Date"].dt.day_name()

# 4. Calculate business KPIs
total_revenue = df["Revenue"].sum()
total_orders = df["Order_ID"].nunique()
total_units = df["Quantity"].sum()
total_customers = df["Customer_ID"].nunique()
average_order_value = total_revenue / total_orders
revenue_per_customer = total_revenue / total_customers
customer_order_counts = df.groupby("Customer_ID")["Order_ID"].nunique()
repeat_customers = (customer_order_counts > 1).sum()
repeat_customer_rate = repeat_customers / len(customer_order_counts) * 100
average_items_per_order = total_units / total_orders

kpis = pd.DataFrame({
    "KPI": [
        "Total Revenue", "Total Orders", "Total Units Sold",
        "Unique Customers", "Average Order Value",
        "Revenue per Customer", "Repeat Customer Rate",
        "Average Items per Order"
    ],
    "Value": [
        round(total_revenue, 2), total_orders, total_units,
        total_customers, round(average_order_value, 2),
        round(revenue_per_customer, 2), round(repeat_customer_rate, 2),
        round(average_items_per_order, 2)
    ]
})
print("\\nBUSINESS KPIs")
print(kpis.to_string(index=False))

# 5. Analyse product, category, region and monthly sales
product_revenue = df.groupby("Product")["Revenue"].sum().sort_values(ascending=False)
category_revenue = df.groupby("Category")["Revenue"].sum().sort_values(ascending=False)
region_revenue = df.groupby("Region")["Revenue"].sum().sort_values(ascending=False)
monthly_revenue = df.groupby("Month")["Revenue"].sum()

print("\\nREVENUE BY PRODUCT")
print(product_revenue)
print("\\nREVENUE BY CATEGORY")
print(category_revenue)
print("\\nREVENUE BY REGION")
print(region_revenue)
print("\\nMONTHLY REVENUE")
print(monthly_revenue)

# 6. Visualizations
sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
product_revenue.plot(kind="bar")
plt.title("Revenue by Product")
plt.xlabel("Product")
plt.ylabel("Revenue")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
region_revenue.plot(kind="bar")
plt.title("Revenue by Region")
plt.xlabel("Region")
plt.ylabel("Revenue")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
category_revenue.plot(kind="bar")
plt.title("Revenue by Category")
plt.xlabel("Category")
plt.ylabel("Revenue")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
monthly_revenue.plot(kind="line", marker="o")
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
customer_order_counts.value_counts().sort_index().plot(kind="bar")
plt.title("Customer Order Frequency")
plt.xlabel("Number of orders per customer")
plt.ylabel("Number of customers")
plt.tight_layout()
plt.show()

# 7. Simple data-backed observations
print("\\nBUSINESS OBSERVATIONS")
print("Top product by revenue:", product_revenue.idxmax())
print("Top region by revenue:", region_revenue.idxmax())
print("Top category by revenue:", category_revenue.idxmax())
print("Repeat customer rate:", round(repeat_customer_rate, 2), "%")
print("\\nAnalysis completed successfully.")

```

## 5. Verified results for this sample dataset

The following figures are calculated from the exact sample data included in this README.

| KPI | Result |
|---|---:|
| Total Revenue | £695,900.00 |
| Total Orders | 20 |
| Total Units Sold | 54 |
| Unique Customers | 10 |
| Average Order Value | £34,795.00 |
| Revenue per Customer | £69,590.00 |
| Repeat Customer Rate | 70.00% |
| Average Items per Order | 2.70 |

### Revenue by product

| Product | Revenue |
|---|---:|
| Laptop | £550,000.00 |
| Monitor | £120,000.00 |
| Keyboard | £14,400.00 |
| Mouse | £11,500.00 |

### Revenue by region

| Region | Revenue |
|---|---:|
| Hyderabad | £260,000.00 |
| Delhi | £188,400.00 |
| Chennai | £137,500.00 |
| Bangalore | £110,000.00 |

### Revenue by category

| Category | Revenue |
|---|---:|
| Electronics | £670,000.00 |
| Accessories | £25,900.00 |

### Monthly revenue

| Month | Revenue |
|---|---:|
| 2026-01 | £695,900.00 |

## 6. Business findings and recommendations

- **Product mix:** Laptop is the highest-revenue product in this sample. Check stock availability and monitor its sales contribution.
- **Regional performance:** Hyderabad is the highest-revenue region in this sample. Investigate what drives its performance before allocating additional marketing budget.
- **Category mix:** Electronics is the leading category by revenue. Compare its margins as well as revenue before making pricing or inventory decisions.
- **Customer retention:** The repeat-customer rate is 70.00% in this sample. A loyalty or follow-up campaign could be tested, then evaluated using repeat purchases.
- **Data limitation:** The dataset covers only 20 generated transactions over 20 days. These findings demonstrate the analysis process and should not be treated as actual market evidence.

## 7. Project conclusion

This project demonstrates a basic end-to-end EDA workflow: dataset creation, inspection, data cleaning, KPI calculation, group-based analysis, visualization and business recommendations. It builds foundational skills in Python and business-oriented data analysis.

## 8. Suggested repository details

**Repository name:** `retail-sales-eda-kpi-analysis`

**Repository description:** `Beginner-friendly retail sales Exploratory Data Analysis (EDA) using Python, Pandas, Matplotlib and Seaborn. Includes dataset creation, data cleaning, 8 business KPIs, sales analysis, charts and business recommendations.`

**Suggested topics:** `python`, `pandas`, `eda`, `data-analysis`, `business-analytics`, `kpi-analysis`, `data-visualization`, `seaborn`, `matplotlib`, `google-colab`

## 9. How to publish

1. On GitHub, create a new public repository named `retail-sales-eda-kpi-analysis`.
2. Add a `README.md` file.
3. Copy this complete document into that README, or upload this downloaded file as `README.md`.
4. Commit the changes.
5. Open the repository and check that the code, KPI tables and recommendations render correctly.

## 10. Skills demonstrated

Python · Pandas · Data Cleaning · Exploratory Data Analysis · KPI Analysis · GroupBy · Data Visualization · Business Recommendations
