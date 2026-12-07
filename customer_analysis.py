"""Week 5: Customer Sales Analysis using Pandas."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "visualizations"
REPORT = ROOT / "report"

def load_data():
    sales = pd.read_csv(DATA / "sales_data.csv")
    customers = pd.read_csv(DATA / "customer_churn.csv")
    required_sales = {"Order_ID","Customer_ID","Order_Date","Product","Quantity","Unit_Price","Discount","Sales_Amount"}
    required_customers = {"Customer_ID","Customer_Name","Region","Segment","Signup_Date","Tenure_Months","Monthly_Charges","Churn"}
    if sales.empty or customers.empty:
        raise ValueError("One or more input datasets are empty.")
    if not required_sales.issubset(sales.columns):
        raise ValueError(f"Sales columns missing: {required_sales-set(sales.columns)}")
    if not required_customers.issubset(customers.columns):
        raise ValueError(f"Customer columns missing: {required_customers-set(customers.columns)}")
    return sales, customers

def clean_data(sales, customers):
    sales = sales.copy()
    customers = customers.copy()
    sales["Order_Date"] = pd.to_datetime(sales["Order_Date"], errors="coerce")
    sales["Quantity"] = pd.to_numeric(sales["Quantity"], errors="coerce")
    sales["Unit_Price"] = pd.to_numeric(sales["Unit_Price"], errors="coerce")
    sales["Discount"] = pd.to_numeric(sales["Discount"], errors="coerce")
    sales["Sales_Amount"] = pd.to_numeric(sales["Sales_Amount"], errors="coerce")
    sales["Product"] = sales["Product"].astype("string").str.strip().str.title()
    sales = sales.dropna(subset=["Order_Date","Customer_ID","Product","Quantity","Unit_Price","Sales_Amount"])
    sales = sales[(sales["Quantity"] > 0) & (sales["Unit_Price"] >= 0) & (sales["Sales_Amount"] >= 0)]
    sales = sales.drop_duplicates()
    customers["Customer_Name"] = customers["Customer_Name"].astype("string").str.strip().str.title()
    customers["Region"] = customers["Region"].fillna("Unknown").astype("string").str.strip().str.title()
    customers["Segment"] = customers["Segment"].astype("string").str.strip().str.title()
    customers["Signup_Date"] = pd.to_datetime(customers["Signup_Date"], errors="coerce")
    customers = customers.drop_duplicates(subset=["Customer_ID"])
    return sales, customers

def analyze(sales, customers):
    data = sales.merge(customers, on="Customer_ID", how="left", validate="many_to_one")
    data["Year"] = data["Order_Date"].dt.year
    data["Month"] = data["Order_Date"].dt.month
    data["Day"] = data["Order_Date"].dt.day
    data["Year_Month"] = data["Order_Date"].dt.to_period("M").astype(str)
    customer_value = data.groupby(["Customer_ID","Customer_Name","Region"], dropna=False).agg(
        Lifetime_Sales=("Sales_Amount","sum"),
        Order_Count=("Order_ID","nunique"),
        Units=("Quantity","sum")
    ).reset_index().sort_values("Lifetime_Sales", ascending=False)
    monthly = data.groupby("Year_Month")["Sales_Amount"].sum().sort_index()
    region = data.groupby("Region")["Sales_Amount"].sum().sort_values(ascending=False)
    product = data.groupby("Product").agg(
        Revenue=("Sales_Amount","sum"), Units=("Quantity","sum"), Orders=("Order_ID","nunique")
    ).sort_values("Revenue",ascending=False)
    pivot = pd.pivot_table(data,index="Region",columns="Segment",values="Sales_Amount",aggfunc="sum",fill_value=0)
    # Multi-condition filtering: AND and OR examples
    high_value = data[(data["Sales_Amount"] >= data["Sales_Amount"].median()) & (data["Quantity"] >= 2)]
    selected = data[(data["Region"] == "North") | (data["Region"] == "West")]
    return data, customer_value, monthly, region, product, pivot, high_value, selected

def create_charts(region, monthly, product, data):
    OUT.mkdir(exist_ok=True)
    region.plot(kind="bar",title="Sales by Region",ylabel="Sales Amount")
    plt.tight_layout(); plt.savefig(OUT/"sales_by_region.png",dpi=150); plt.close()
    monthly.plot(kind="line",marker="o",title="Monthly Sales Trend",ylabel="Sales Amount")
    plt.xticks(rotation=60); plt.grid(True,alpha=.3); plt.tight_layout()
    plt.savefig(OUT/"monthly_sales_trend.png",dpi=150); plt.close()
    product["Revenue"].head(8).sort_values().plot(kind="barh",title="Revenue by Product",xlabel="Sales Amount")
    plt.tight_layout(); plt.savefig(OUT/"product_performance.png",dpi=150); plt.close()
    data.groupby("Segment")["Sales_Amount"].sum().plot(kind="pie",autopct="%1.1f%%",title="Sales Share by Segment")
    plt.ylabel(""); plt.tight_layout(); plt.savefig(OUT/"segment_sales_share.png",dpi=150); plt.close()

def main():
    DATA.mkdir(exist_ok=True); REPORT.mkdir(exist_ok=True)
    sales, customers = load_data()
    sales, customers = clean_data(sales, customers)
    data, customer_value, monthly, region, product, pivot, high_value, selected = analyze(sales, customers)
    create_charts(region, monthly, product, data)
    data.to_csv(REPORT/"merged_sales_customer_data.csv",index=False)
    customer_value.to_csv(REPORT/"customer_value_summary.csv",index=False)
    pivot.to_csv(REPORT/"region_segment_pivot.csv")
    print("CUSTOMER SALES ANALYSIS")
    print(f"Total revenue: ${data['Sales_Amount'].sum():,.2f}")
    print(f"Unique customers purchasing: {data['Customer_ID'].nunique()}")
    print(f"Average order value: ${data.groupby('Order_ID')['Sales_Amount'].sum().mean():,.2f}")
    print(f"Top customer: {customer_value.iloc[0]['Customer_Name']} - ${customer_value.iloc[0]['Lifetime_Sales']:,.2f}")
    print(f"Top region: {region.index[0]}; top product: {product.index[0]}")
    print(f"Best month: {monthly.idxmax()}")
    print("Saved merged data, customer summary, pivot table and charts.")
if __name__ == "__main__":
    main()
