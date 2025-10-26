# Databricks notebook source

from data_platform.constants.mg_units import KILOGRAM, LITER, PIECE
from data_platform.utils import schema, setup_spark
from pyspark.sql import Column
from pyspark.sql import functions as F
from pyspark.sql.dataframe import DataFrame
from pyspark.sql.types import DataType, DecimalType

from offer_harvester.retailers import (
    BILLA,
    BILLA_PLUS,
    EUROSPAR,
    HOFER,
    INTERSPAR,
    LIDL,
    SPAR,
    SPAR_GOURMET,
)

# COMMAND ----------
COUNTRY = "at"

PENNY = 12802


RETAILERS = [
    HOFER,
    LIDL,
    SPAR,
    EUROSPAR,
    INTERSPAR,
    SPAR_GOURMET,
    BILLA,
    BILLA_PLUS,
    PENNY,
]

spark, db = setup_spark()

# %%


ROUNDING_DIGITS = 2


def data_type_casting(df: DataFrame, columns: list[str], new_type: DataType):
    for column in columns:
        df = df.withColumn(
            column, F.round(F.col(column).cast(new_type), ROUNDING_DIGITS)
        )

    return df


def _convert_unit(unit_id: Column) -> Column:
    return (
        F.when(unit_id == LITER.id, LITER.name)
        .when(unit_id == KILOGRAM.id, KILOGRAM.name)
        .when(unit_id == PIECE.id, PIECE.name)
        .otherwise("?")
    )


# COMMAND ----------

country = COUNTRY
retailers = RETAILERS


offer = spark.table(f"{schema.bronze}.marktguru_{country}_offer")
product_to_category = spark.table(
    f"{schema.bronze}.marktguru_{country}_product_to_category"
).drop_duplicates(subset=["product_id"])
category = spark.table(f"{schema.bronze}.marktguru_{country}_category")
product = spark.table(f"{schema.bronze}.marktguru_{country}_product")
brand = spark.table(f"{schema.bronze}.marktguru_{country}_advertiser")
offer_text = spark.table(f"{schema.bronze}.marktguru_{country}_offer_text")
offer_extension = spark.table(f"{schema.bronze}.marktguru_{country}_offer_extension")


leaflet = spark.table(f"{schema.bronze}.marktguru_{country}_leaflet")
leaflet_to_region = spark.table(
    f"{schema.bronze}.marktguru_{country}_leaflet_to_region"
)
region_to_location = spark.table(
    f"{schema.bronze}.marktguru_{country}_region_to_location"
)
location = spark.table(f"{schema.bronze}.marktguru_{country}_location")
location_to_zipcode = spark.table(
    f"{schema.bronze}.marktguru_{country}_location_to_zip_code"
)
zip_code = spark.table(f"{schema.bronze}.marktguru_{country}_zip_code")
leaflet_flight = spark.table(f"{schema.bronze}.marktguru_{country}_leaflet_flight")
reference = spark.table(f"{schema.bronze}.marktguru_{country}_advertisement_reference")
advertiser = spark.table(f"{schema.bronze}.marktguru_{country}_advertiser")
leaflet_page = spark.table(f"{schema.bronze}.marktguru_{country}_leaflet_page")

result = (
    reference.join(leaflet_page, leaflet_page.id == reference.leaflet_page_id)
    .join(leaflet_flight, reference.leaflet_flight_id == leaflet_flight.id)
    .join(advertiser, leaflet_flight.advertiser_id == advertiser.id)
    .join(offer, offer["id"] == reference["offer_id"])
    .join(product, product["id"] == offer["product_id"], "left")
    .join(brand, brand["id"] == product["advertiser_id"], "left")
    .join(offer_text, offer_text["offer_id"] == offer["id"], "left")
    .join(
        product_to_category,
        product_to_category["product_id"] == product["id"],
        "left",
    )
    .join(
        category,
        product_to_category["category_id"] == category["id"],
        "left",
    )
    # .join(leaflet, leaflet.leaflet_flight_id == leaflet_flight.id)
    # .join(leaflet_to_region, leaflet.id == leaflet_to_region.leaflet_id)
    # .join(
    #     region_to_location, leaflet_to_region.region_id == region_to_location.region_id
    # )
    # .join(
    #     location_to_zipcode,
    #     region_to_location.location_id == location_to_zipcode.location_id,
    # )
    # .join(zip_code, location_to_zipcode.zip_code_id == zip_code.id)
    .select(
        product["id"].alias("product_id"),
        # zip_code["zip_code"],
        reference.id.alias("advertisement_reference_id"),
        leaflet_page.id.alias("page_id"),
        reference["offer_id"],
        reference["advertisement_reference_type_id"],
        # leaflet["id"].alias("leaflet_id"),
        leaflet_flight["id"].alias("leaflet_flight_id"),
        leaflet_flight["valid_from"].alias("leaflet_flight_valid_from"),
        leaflet_flight["valid_to"].alias("leaflet_flight_valid_to"),
        advertiser["id"].alias("retailer_id"),
        advertiser["name"].alias("retailer_name"),
        category["id"].alias("category_id"),
        category["name"].alias("category_name"),
        F.when(brand["name"] == "thisisnobrand123", "")
        .otherwise(brand["name"])
        .alias("brand_name"),
        product["name"].alias("product_name"),
        offer["price"],
        offer["old_price"],
        offer["reference_price"],
        offer["volume"],
        offer["quantity"],
        _convert_unit(product["unit_id"]).alias("unit"),
        offer_text["text_string"].alias("description"),
    )
    # .filter(product_to_category["category_id"].isin(BONSY_FMCG_CATEGORY_IDS))
)

columns_to_cast = ["price", "volume", "quantity", "old_price", "reference_price"]
offers = data_type_casting(result, columns_to_cast, DecimalType(12, ROUNDING_DIGITS))


# %%

# Add retaieler grouping
offers = offers.withColumn(
    "retailer_group",
    F.when(
        F.col("retailer_id").isin([BILLA, BILLA_PLUS]),
        "BILLA",
    )
    .when(
        F.col("retailer_id").isin([SPAR, EUROSPAR, INTERSPAR, SPAR_GOURMET]),
        "SPAR",
    )
    .when(
        F.col("retailer_id").isin([LIDL]),
        "LIDL",
    )
    .when(
        F.col("retailer_id").isin([HOFER]),
        "HOFER",
    )
    .when(
        F.col("retailer_id").isin([PENNY]),
        "PENNY",
    )
    .otherwise(F.col("retailer_name")),
)

# %%
# Initial dataset before filtering
print("=== INITIAL DATASET ===")
initial_count = offers.count()
initial_products = offers.select("product_id").distinct().count()
initial_product_retailer_groups = (
    offers.select("product_id", "retailer_group").distinct().count()
)
print(f"Total rows: {initial_count:,}")
print(f"Unique products: {initial_products:,}")
print(f"Unique product-retailer groups: {initial_product_retailer_groups:,}")
print()

# Step 1: Filter by date range (2022-01-01 to 2024-12-31)
offers_step1 = offers.filter(leaflet_flight.valid_from >= "2022-01-01").filter(
    leaflet_flight.valid_from <= "2024-12-31"
)
print("=== AFTER DATE FILTERING (2022-2024) ===")
step1_count = offers_step1.count()
step1_products = offers_step1.select("product_id").distinct().count()
step1_product_retailer_groups = (
    offers_step1.select("product_id", "retailer_group").distinct().count()
)
print(f"Total rows: {step1_count:,}")
print(f"Unique products: {step1_products:,}")
print(f"Unique product-retailer groups: {step1_product_retailer_groups:,}")
print(f"Rows removed: {initial_count - step1_count:,}")
print()

# Step 2: Filter by retailers
offers_step2 = offers_step1.filter(advertiser.id.isin(retailers))
print("=== AFTER RETAILER FILTERING ===")
step2_count = offers_step2.count()
step2_products = offers_step2.select("product_id").distinct().count()
step2_product_retailer_groups = (
    offers_step2.select("product_id", "retailer_group").distinct().count()
)
print(f"Total rows: {step2_count:,}")
print(f"Unique products: {step2_products:,}")
print(f"Unique product-retailer groups: {step2_product_retailer_groups:,}")
print(f"Rows removed: {step1_count - step2_count:,}")
print()

# Step 3: Filter by old_price not null
offers_step3 = offers_step2.filter(F.col("old_price").isNotNull())
print("=== AFTER OLD_PRICE NOT NULL FILTERING ===")
step3_count = offers_step3.count()
step3_products = offers_step3.select("product_id").distinct().count()
step3_product_retailer_groups = (
    offers_step3.select("product_id", "retailer_group").distinct().count()
)
print(f"Total rows: {step3_count:,}")
print(f"Unique products: {step3_products:,}")
print(f"Unique product-retailer groups: {step3_product_retailer_groups:,}")
print(f"Rows removed: {step2_count - step3_count:,}")
print()

# Step 4: Filter by category scanning enabled
offers_filtered = offers_step3.filter(category.scanning_enabled)
print("=== AFTER CATEGORY SCANNING ENABLED FILTERING ===")
step4_count = offers_filtered.count()
step4_products = offers_filtered.select("product_id").distinct().count()
step4_product_retailer_groups = (
    offers_filtered.select("product_id", "retailer_group").distinct().count()
)
print(f"Total rows: {step4_count:,}")
print(f"Unique products: {step4_products:,}")
print(f"Unique product-retailer groups: {step4_product_retailer_groups:,}")
print(f"Rows removed: {step3_count - step4_count:,}")
print()

# %%

MIN_RETAILER_GROUPS = 2
MIN_YEAR_MONTHS_PER_RETAILER_GROUP = 3

# Add a year_month column based on leaflet flight start date
offers_filtered = offers_filtered.withColumn(
    "year_month", F.date_format("leaflet_flight_valid_from", "yyyy-MM")
)

# Aggregate to count unique retailer groups and year_months per product_id
offer_aggregates = (
    offers_filtered.select("product_id", "retailer_group", "year_month")
    .distinct()  # ensure uniqueness before grouping
    .groupBy("product_id")
    .agg(
        F.countDistinct("retailer_group").alias("num_retailer_groups"),
        F.countDistinct(F.struct("retailer_group", "year_month")).alias(
            "group_month_combinations"
        ),
    )
)

# Filter offer_ids based on your criteria
qualified_offer_ids = offer_aggregates.filter(
    (F.col("num_retailer_groups") >= MIN_RETAILER_GROUPS)
    & (
        F.col("group_month_combinations")
        >= MIN_RETAILER_GROUPS * MIN_YEAR_MONTHS_PER_RETAILER_GROUP
    )
).select("product_id")

# Join back to the filtered dataset
offers_final = offers_filtered.join(qualified_offer_ids, on="product_id", how="inner")

print("=== AFTER MIN RETAILER GROUPS & YEAR_MONTHS FILTERING ===")
final_count = offers_final.count()
final_products = offers_final.select("product_id").distinct().count()
final_product_retailer_groups = (
    offers_final.select("product_id", "retailer_group").distinct().count()
)
print(f"Total rows: {final_count:,}")
print(f"Unique products: {final_products:,}")
print(f"Unique product-retailer groups: {final_product_retailer_groups:,}")
print(f"Rows removed: {step4_count - final_count:,}")
print()

print("=== OVERALL SUMMARY ===")
print(f"Starting rows: {initial_count:,}")
print(f"Final rows: {final_count:,}")
print(f"Total rows removed: {initial_count - final_count:,}")
print(f"Retention rate: {final_count / initial_count * 100:.2f}%")
print()
print(f"Starting products: {initial_products:,}")
print(f"Final products: {final_products:,}")
print(f"Products removed: {initial_products - final_products:,}")
print(f"Product retention rate: {final_products / initial_products * 100:.2f}%")

# %%
# %%
leaflets_per_state = (
    location.join(
        region_to_location,
        region_to_location.location_id == location.id,
        "inner",
    )
    .join(
        leaflet_to_region,
        leaflet_to_region.region_id == region_to_location.region_id,
        "inner",
    )
    .join(
        leaflet,
        leaflet.id == leaflet_to_region.leaflet_id,
        "inner",
    )
    .select("state", "leaflet_flight_id")
    .drop_duplicates()
)

# %%
offers_final = offers_final.join(
    leaflets_per_state,
    leaflets_per_state.leaflet_flight_id == offers_final.leaflet_flight_id,
    "inner",
).drop(leaflets_per_state.leaflet_flight_id)

# # %%
# offers_filtered = (
#     offers.filter(leaflet_flight.valid_from >= "2022-01-01")
#     .filter(leaflet_flight.valid_to <= "2024-12-31")
#     .filter((advertiser.id.isin(retailers)))
#     .filter(F.col("old_price").isNotNull())
#     .filter(category.scanning_enabled)
# )

# # %%

# MIN_RETAILER_GROUPS = 2
# MIN_YEAR_MONTHS_PER_RETAILER_GROUP = 3

# # Add a year_month column based on leaflet flight start date
# offers_filtered = offers_filtered.withColumn(
#     "year_month", F.date_format("leaflet_flight_valid_from", "yyyy-MM")
# )

# # Aggregate to count unique retailer groups and year_months per product_id
# offer_aggregates = (
#     offers_filtered.select("product_id", "retailer_group", "year_month")
#     .distinct()  # ensure uniqueness before grouping
#     .groupBy("product_id")
#     .agg(
#         F.countDistinct("retailer_group").alias("num_retailer_groups"),
#         F.countDistinct(F.struct("retailer_group", "year_month")).alias(
#             "group_month_combinations"
#         ),
#     )
# )

# # Filter offer_ids based on your criteria
# qualified_offer_ids = offer_aggregates.filter(
#     (F.col("num_retailer_groups") >= MIN_RETAILER_GROUPS)
#     & (
#         F.col("group_month_combinations")
#         >= MIN_RETAILER_GROUPS * MIN_YEAR_MONTHS_PER_RETAILER_GROUP
#     )
# ).select("product_id")

# # Join back to the filtered dataset
# offers_final = offers_filtered.join(qualified_offer_ids, on="product_id", how="inner")

# # %%
# offers_final.count()

# %%
from pyspark.sql import functions as F

offers_final = (
    offers_final.withColumn("year", F.year("leaflet_flight_valid_from"))
    .withColumn(
        "week", F.format_string("%02d", F.weekofyear("leaflet_flight_valid_from"))
    )
    .withColumn("year_week", F.concat_ws("-", F.col("year"), F.col("week")))
    .withColumn(
        "has_discount",
        F.when((F.col("old_price") > F.col("price")), F.lit(1)).otherwise(F.lit(0)),
    )
)

# %%
binary_ts = (
    offers_final.select(
        "product_id",
        "product_name",
        "state",
        "year_week",
        "retailer_group",
        "category_id",
        "category_name",
        "brand_name",
        "has_discount",
    )
    .distinct()
    .groupBy(
        "product_id",
        "product_name",
        "state",
        "category_id",
        "category_name",
        "brand_name",
        "year_week",
        "retailer_group",
    )
    .agg(F.max("has_discount").alias("discount_flag"))
    .orderBy("product_id", "year_week")
    .toPandas()
)

# %%
binary_ts.to_csv("./time_series.csv", index=False)

# %%
