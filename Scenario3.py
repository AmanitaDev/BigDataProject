from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, when, lit, avg, round
import sys
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe # Ensure patheffects is imported for safety

# --- 1. Initialize Spark Session ---
try:
    spark = SparkSession.builder \
        .appName("Scenario3RevenueFeatureImportance") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
except Exception as e:
    print(f"Error initializing Spark Session: {e}", file=sys.stderr)
    sys.exit(1)

print("Spark Session Initialized.")

# --- 2. Configuration and Data Loading ---
FILE_PATH = "data/mobile_game_inapp_purchases.csv"

try:
    # Load the dataset
    df = spark.read.csv(FILE_PATH, header=True, inferSchema=True)
    print(f"Data loaded successfully. Total rows: {df.count()}")
except Exception as e:
    print(f"Error loading data from {FILE_PATH}: {e}", file=sys.stderr)
    spark.stop()
    sys.exit(1)

# --- 3. Data Cleaning and Feature Engineering ---

# 3.1 Impute Missing Numeric Age
# Calculate the mean age for imputation
mean_age = df.agg(avg(col("Age"))).collect()[0][0]
df = df.fillna({"Age": mean_age})

# 3.2 Impute Missing Categorical GameGenre
df = df.fillna({"GameGenre": "Unknown"})

# 3.3 Create the Age Group Feature (Required for Aggregation)
df_processed = df.withColumn(
    "AgeGroup",
    when(col("Age") < 18, lit("Under 18"))
    .when((col("Age") >= 18) & (col("Age") <= 24), lit("18-24"))
    .when((col("Age") >= 25) & (col("Age") <= 34), lit("25-34"))
    .when((col("Age") >= 35) & (col("Age") <= 44), lit("35-44"))
    .when((col("Age") >= 45) & (col("Age") <= 54), lit("45-54"))
    .otherwise(lit("55+"))
)

# 3.4 Filter for purchases only and clean purchase amount
# Replace null purchase amounts with 0 and filter for valid genres
df_revenue = df_processed.withColumn(
    "IAP_Amount",
    when(col("InAppPurchaseAmount").isNull(), 0.0).otherwise(col("InAppPurchaseAmount")).cast("double")
).filter(col("IAP_Amount") > 0.0) # Only include rows with actual purchases for revenue calculation


# --- 4. Multi-Dimensional Aggregation Methodology ---

# Group by Genre and Age Group, summing the IAP_Amount
revenue_analysis_df = df_revenue.groupBy("GameGenre", "AgeGroup").agg(
    round(spark_sum("IAP_Amount"), 2).alias("TotalRevenue")
).orderBy(col("TotalRevenue").desc())

print("\n--- Scenario 3: Revenue Contribution by Game Genre and Age Group (Top 10) ---")
revenue_analysis_df.show(10, truncate=False)

# Collect data to Pandas for Matplotlib visualization
try:
    pandas_df = revenue_analysis_df.toPandas()
except Exception as e:
    print(f"Error converting Spark DataFrame to Pandas: {e}", file=sys.stderr)
    spark.stop()
    sys.exit(1)

# --- 5. Visualization (Horizontal Stacked Bar Chart - Requested Style) ---

# Define a consistent order for Age Groups for consistent stacking
age_group_order = ["Under 18", "18-24", "25-34", "35-44", "45-54", "55+"]

# Pivot the data for stacked bar plotting
pivot_df = pandas_df.pivot_table(
    index='GameGenre',
    columns='AgeGroup',
    values='TotalRevenue',
    fill_value=0
)

# Reorder columns based on the defined age group order
pivot_df = pivot_df.reindex(columns=age_group_order, fill_value=0)

# Sort the genres by total revenue for better visual hierarchy
pivot_df['Total'] = pivot_df.sum(axis=1)
# Sort ASC for horizontal plot (highest bars on top/right)
pivot_df = pivot_df.sort_values(by='Total', ascending=True).drop(columns=['Total'])

# Create the Stacked Bar Chart (Horizontal)
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(12, 10))

# Use requested colormap: 'viridis'
pivot_df.plot(kind='barh', stacked=True, ax=ax, colormap='viridis')

# --- Highlight Logic Setup ---

# 5.1 Find the single segment with the maximum revenue across the entire chart
max_revenue = 0
max_genre = None
max_age_group = None

for genre in pivot_df.index:
    for age_group in pivot_df.columns:
        revenue = pivot_df.loc[genre, age_group]
        if revenue > max_revenue:
            max_revenue = revenue
            max_genre = genre
            max_age_group = age_group



# --- 5.3 Highlight the Biggest Value Holder PER CATEGORY (Genre) ---

for i, genre in enumerate(pivot_df.index):
    # Find the Age Group with the highest revenue contribution for this specific genre
    genre_data = pivot_df.loc[genre]
    top_age_group = genre_data.idxmax()
    top_revenue = genre_data[top_age_group]

    # Calculate the cumulative width (left side of the segment)
    age_groups_before = age_group_order[:age_group_order.index(top_age_group)]
    left_cumulative_width = genre_data[age_groups_before].sum()

    # Calculate the center point of the target segment for annotation placement
    center_width = left_cumulative_width + (top_revenue / 2)

    # Do not re-annotate the overall maximum with the smaller label
    is_overall_max = (genre == max_genre and top_age_group == max_age_group)
    
    if top_revenue > 0 and is_overall_max:
        ax.annotate(
            f'{top_age_group} / {top_revenue}',
            xy=(center_width, i),
            xytext=(center_width, i),
            ha='center', va='center',
            fontsize=12,
            color='red',
            fontweight='bold',
            path_effects=[
                pe.withStroke(linewidth=1.5, foreground="black")
            ]
        )

    # Only annotate if the revenue contribution is substantial enough (> 10%)
    if top_revenue > 0 and top_revenue / pivot_df.loc[genre].sum() > 0.1 and not is_overall_max:
        ax.annotate(
            f'{top_age_group} / {top_revenue}',
            xy=(center_width, i),
            xytext=(center_width, i),
            ha='center', va='center',
            fontsize=12,
            color='white',
            fontweight='bold',
            path_effects=[
                pe.withStroke(linewidth=1.5, foreground="black")
            ]
        )
    elif top_revenue > 0 and not is_overall_max:
        # For smaller dominant segments, place the label outside the bar to the right
        ax.annotate(
            f'Top: {top_age_group} / {top_revenue}',
            xy=(pivot_df.loc[genre].sum(), i), # End of the bar
            xytext=(pivot_df.loc[genre].sum() + 50, i), # Shift text slightly off the bar
            ha='left', va='center',
            fontsize=12,
            color='black'
        )

# ----------------------------------------

# Add labels and title
ax.set_title('Total Revenue Contribution by Game Genre, Segmented by Age Group', fontsize=18, pad=20)
ax.set_ylabel('Game Genre', fontsize=12) # Y-axis now shows Genres
ax.set_xlabel('Total Revenue ($)', fontsize=12) # X-axis now shows Revenue

# Format X-axis ticks to display comma separators for currency (Horizontal)
ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))

ax.legend(title='Age Group', loc='lower right', frameon=True)
ax.tick_params(axis='y', rotation=0) # Ensure Y labels (Genres) are horizontal
plt.tight_layout()

# Save the plot
PLOT_FILENAME = "Scenario3_revenue_stacked_bar_chart.png"
try:
    plt.savefig(PLOT_FILENAME)
    print(f"\nStacked Bar Chart saved as {PLOT_FILENAME}")
except Exception as e:
    print(f"Error saving plot: {e}", file=sys.stderr)

print(f"\n")


# --- 6. Final Summary ---
# Find the overall most profitable combination
top_combination = revenue_analysis_df.limit(1).collect()[0]

print("\n--- Key Findings Summary (Geographic & Demographic) ---")
print("The analysis reveals the most valuable Game Genre and Age Group combinations:")
print(f"1. **Overall Highest Revenue Combination:** Game Genre '{top_combination['GameGenre']}' with Age Group '{top_combination['AgeGroup']}' generated the maximum total revenue of ${top_combination['TotalRevenue']:.2f}.")
print("2. **Visualization Insight:** The horizontal stacked bar chart uses the 'viridis' color scheme. The **Overall Maximum** segment is clearly marked with a red annotation and arrow, while the largest contributing Age Group within *each* Genre is also highlighted.")

# Stop Spark Session
spark.stop()