from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
DATA=BASE/"DataCoSupplyChainDataset.csv"
PLOTS=BASE/"plots"
PLOTS.mkdir(exist_ok=True)
df=pd.read_csv(DATA,encoding="latin1",low_memory=False)
source_shape=df.shape
df.columns=df.columns.str.strip()
df["order_dt"]=pd.to_datetime(df["order date (DateOrders)"],errors="coerce")
df["delivery_gap_days"]=df["Days for shipping (real)"]-df["Days for shipment (scheduled)"]

# Remove direct customer identifiers from the analysis copy; source CSV remains unchanged.
private=["Customer Email","Customer Password","Customer Fname","Customer Lname","Customer Street","Customer Zipcode"]
eda=df.drop(columns=[c for c in private if c in df.columns]).copy()

print("Original source shape:",source_shape,"(rows, columns)")
print("Unique orders:",df["Order Id"].nunique()," | order-item rows:",df["Order Item Id"].nunique())
print("Date range:",df["order_dt"].min(),"to",df["order_dt"].max())
print("Exact duplicate rows:",df.duplicated().sum())
print("Missing values (top):\\n",df.isna().sum().sort_values(ascending=False).head(10))
print("Late-risk percentage:",round(100*df["Late_delivery_risk"].mean(),2))
print("Delivery status percentages:\\n",(100*df["Delivery Status"].value_counts(normalize=True)).round(2))
print("Mean actual/scheduled days:",round(df["Days for shipping (real)"].mean(),2),round(df["Days for shipment (scheduled)"].mean(),2))
print("Shipping-mode summary:\\n",df.groupby("Shipping Mode").agg(records=("Order Id","size"),actual_days=("Days for shipping (real)","mean"),scheduled_days=("Days for shipment (scheduled)","mean"),late_risk=("Late_delivery_risk","mean")).round(3))
print("Market summary:\\n",df.groupby("Market").agg(records=("Order Id","size"),sales=("Sales","sum"),late_risk=("Late_delivery_risk","mean")).round(2))

def save(name):
    plt.tight_layout()
    plt.savefig(PLOTS/name,dpi=160,bbox_inches="tight")
    plt.close()

counts=df["Delivery Status"].value_counts()
plt.figure(figsize=(8,4.5)); plt.bar(counts.index,counts.values); plt.title("Delivery status distribution"); plt.xticks(rotation=18,ha="right"); save("01_delivery_status.png")
risk=df.groupby("Shipping Mode")["Late_delivery_risk"].mean().sort_values(ascending=False)*100
plt.figure(figsize=(8,4.5)); plt.bar(risk.index,risk.values); plt.title("Late-delivery risk by shipping mode"); plt.ylabel("Risk-flagged rows (%)"); save("02_late_risk_by_mode.png")
plt.figure(figsize=(8,4.5)); plt.hist(df["Days for shipping (real)"],bins=range(0,int(df["Days for shipping (real)"].max())+2),edgecolor="black"); plt.title("Actual shipping duration"); plt.xlabel("Days"); save("03_shipping_days_histogram.png")
modes=list(df["Shipping Mode"].dropna().unique())
plt.figure(figsize=(8,4.5)); plt.boxplot([df.loc[df["Shipping Mode"]==m,"Days for shipping (real)"] for m in modes],labels=modes); plt.title("Shipping duration by mode"); plt.xticks(rotation=15); save("04_shipping_mode_boxplot.png")
plt.figure(figsize=(8,4.5)); plt.scatter(df["Sales"],df["Order Profit Per Order"],alpha=.18,s=9); plt.title("Sales versus recorded profit"); plt.xlabel("Sales"); plt.ylabel("Order Profit Per Order"); save("05_sales_profit_scatter.png")
monthly=df.groupby(df.order_dt.dt.to_period("M"))["Sales"].sum()
plt.figure(figsize=(9,4.5)); plt.plot(monthly.index.astype(str),monthly.values); plt.title("Monthly sales trend"); plt.xticks(monthly.index.astype(str)[::4],rotation=45,ha="right"); save("06_monthly_sales.png")
eda.to_csv(BASE/"logistics_eda_cleaned.csv",index=False)
print("Charts saved in",PLOTS)
