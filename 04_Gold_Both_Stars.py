# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 — Gold Layer for Both Stars
# MAGIC Homework "A Professional Gold Layer for Both Stars" (Lesson 5).
# MAGIC - **Sales** gold table by category × quarter: total_revenue, order_count, units_sold, avg_order_value, avg_selling_price
# MAGIC - **Purchasing** gold table by vendor × quarter: total_spend, order_count, units_ordered, avg_order_value, avg_lead_time_days
# MAGIC - One **metric view** per star on top of each gold table
# MAGIC
# MAGIC Idempotent: every write is a full overwrite, so re-running the job never duplicates data.

# COMMAND ----------

# Cell 1 — Configuration
from pyspark.sql import functions as F

SILVER = "adventure_works.silver"
GOLD = "adventure_works.gold"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {GOLD}")

def quarter_of(col):
    ts = F.to_timestamp(col)
    return F.concat(F.year(ts).cast("string"), F.lit("-Q"), F.quarter(ts).cast("string"))

def write(df, name):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.{name}")
    print(f"{GOLD}.{name}: {spark.table(f'{GOLD}.{name}').count():,} rows written")

# COMMAND ----------

# Cell 2 — Sales star: KPIs by category and quarter
sod = spark.table(f"{SILVER}.sales_order_detail")
prod = spark.table(f"{SILVER}.product").select("ProductID", "ProductLine")

pl = F.upper(F.trim(F.col("ProductLine")))
category = (F.when(pl == "R", "Road").when(pl == "M", "Mountain")
             .when(pl == "S", "Standard").when(pl == "T", "Touring").otherwise("Other"))

sales = (sod.join(prod, "ProductID", "left")
            .withColumn("category", category)
            .withColumn("quarter", quarter_of("ModifiedDate"))   # no SalesOrderHeader: ModifiedDate is the date proxy
            .groupBy("category", "quarter")
            .agg(F.sum(F.col("LineTotal").cast("decimal(19,4)")).alias("total_revenue"),
                 F.countDistinct("SalesOrderID").alias("order_count"),
                 F.sum("OrderQty").cast("bigint").alias("units_sold"))
            .withColumn("avg_order_value", F.col("total_revenue") / F.col("order_count"))
            .withColumn("avg_selling_price", F.col("total_revenue") / F.col("units_sold")))

write(sales, "sales_kpis_by_category_quarter")

# COMMAND ----------

# Cell 3 — Purchasing star: KPIs by vendor and quarter
pod = spark.table(f"{SILVER}.purchase_order_detail")
poh = spark.table(f"{SILVER}.purchase_order_header")
ven = spark.table(f"{SILVER}.vendor").select(F.col("BusinessEntityID").alias("VendorID"),
                                             F.col("Name").alias("vendor"))

# One row per purchase order: lead time is a property of the order, not of each line
po_lines = (pod.groupBy("PurchaseOrderID")
               .agg(F.sum(F.col("LineTotal").cast("decimal(19,4)")).alias("spend"),
                    F.sum("OrderQty").cast("bigint").alias("units")))
po = (poh.select("PurchaseOrderID", "VendorID", "OrderDate", "ShipDate")
         .join(po_lines, "PurchaseOrderID", "inner")
         .withColumn("lead_time_days", F.datediff(F.to_date("ShipDate"), F.to_date("OrderDate")))
         .withColumn("quarter", quarter_of("OrderDate")))

purchasing = (po.join(ven, "VendorID", "left")
                .withColumn("vendor", F.coalesce("vendor", F.concat(F.lit("Vendor "), F.col("VendorID").cast("string"))))
                .groupBy("vendor", "quarter")
                .agg(F.sum("spend").alias("total_spend"),
                     F.count("PurchaseOrderID").alias("order_count"),
                     F.sum("units").alias("units_ordered"),
                     F.sum("lead_time_days").cast("bigint").alias("total_lead_time_days"))
                .withColumn("avg_order_value", F.col("total_spend") / F.col("order_count"))
                .withColumn("avg_lead_time_days", F.col("total_lead_time_days") / F.col("order_count")))

write(purchasing, "purchasing_kpis_by_vendor_quarter")

# COMMAND ----------

# Cell 4 — One metric view per star (governed definitions on top of the gold tables)
spark.sql(f"""
CREATE OR REPLACE VIEW {GOLD}.sales_kpi_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
source: {GOLD}.sales_kpis_by_category_quarter
comment: Sales star KPIs by product category and quarter (ModifiedDate is the date proxy).
dimensions:
  - name: category
    expr: category
  - name: quarter
    expr: quarter
measures:
  - name: Total Revenue
    expr: SUM(total_revenue)
  - name: Order Count
    expr: SUM(order_count)
  - name: Units Sold
    expr: SUM(units_sold)
  - name: Avg Order Value
    expr: SUM(total_revenue) / SUM(order_count)
  - name: Avg Selling Price
    expr: SUM(total_revenue) / SUM(units_sold)
$$
""")

spark.sql(f"""
CREATE OR REPLACE VIEW {GOLD}.purchasing_kpi_metrics
WITH METRICS LANGUAGE YAML AS $$
version: 1.1
source: {GOLD}.purchasing_kpis_by_vendor_quarter
comment: Purchasing star KPIs by vendor and quarter (OrderDate).
dimensions:
  - name: vendor
    expr: vendor
  - name: quarter
    expr: quarter
measures:
  - name: Total Spend
    expr: SUM(total_spend)
  - name: Order Count
    expr: SUM(order_count)
  - name: Units Ordered
    expr: SUM(units_ordered)
  - name: Avg Order Value
    expr: SUM(total_spend) / SUM(order_count)
  - name: Avg Lead Time Days
    expr: SUM(total_lead_time_days) / SUM(order_count)
$$
""")
print("Metric views created: sales_kpi_metrics, purchasing_kpi_metrics")

# COMMAND ----------

# Cell 5 — Verification: gold reconciles with silver, metric views return the same totals
silver_rev = sod.agg(F.sum(F.col("LineTotal").cast("decimal(19,4)"))).first()[0]
gold_rev = spark.table(f"{GOLD}.sales_kpis_by_category_quarter").agg(F.sum("total_revenue")).first()[0]
silver_spend = pod.agg(F.sum(F.col("LineTotal").cast("decimal(19,4)"))).first()[0]
gold_spend = spark.table(f"{GOLD}.purchasing_kpis_by_vendor_quarter").agg(F.sum("total_spend")).first()[0]
silver_pos = poh.count()
gold_pos = spark.table(f"{GOLD}.purchasing_kpis_by_vendor_quarter").agg(F.sum("order_count")).first()[0]

mv_rev = spark.sql(f"SELECT MEASURE(`Total Revenue`) FROM {GOLD}.sales_kpi_metrics").first()[0]
mv_spend = spark.sql(f"SELECT MEASURE(`Total Spend`) FROM {GOLD}.purchasing_kpi_metrics").first()[0]

checks = [
    ("sales revenue: silver = gold", silver_rev, gold_rev),
    ("sales revenue: gold = metric view", gold_rev, mv_rev),
    ("purchase spend: silver = gold", silver_spend, gold_spend),
    ("purchase spend: gold = metric view", gold_spend, mv_spend),
    ("purchase orders: silver = gold", silver_pos, gold_pos),
]
display(spark.createDataFrame([(n, str(a), str(b), abs(float(a) - float(b)) < 0.01) for n, a, b in checks],
                              "check string, expected string, actual string, ok boolean"))
assert all(abs(float(a) - float(b)) < 0.01 for _, a, b in checks), "Gold checks failed"
print("Both stars built and verified.")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Cell 6 — Demo queries for the deliverable (queryable from Catalog Explorer / SQL Editor)
# MAGIC SELECT category,
# MAGIC        MEASURE(`Total Revenue`)     AS total_revenue,
# MAGIC        MEASURE(`Units Sold`)        AS units_sold,
# MAGIC        MEASURE(`Avg Selling Price`) AS avg_selling_price
# MAGIC FROM adventure_works.gold.sales_kpi_metrics
# MAGIC GROUP BY category
# MAGIC ORDER BY total_revenue DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT vendor,
# MAGIC        MEASURE(`Total Spend`)        AS total_spend,
# MAGIC        MEASURE(`Order Count`)        AS order_count,
# MAGIC        MEASURE(`Avg Lead Time Days`) AS avg_lead_time_days
# MAGIC FROM adventure_works.gold.purchasing_kpi_metrics
# MAGIC GROUP BY vendor
# MAGIC ORDER BY total_spend DESC
# MAGIC LIMIT 10;