from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date, datediff, lit, max as spark_max
from pyspark.ml.stat import Correlation
from pyspark.ml.feature import VectorAssembler
import sys
import matplotlib.pyplot as plt
import numpy as np
# Removed unused matplotlib imports for binning/coloring

# --- 1. Initialize Spark Session ---
try:
    spark = SparkSession.builder \
        .appName("Scenario4bPurchaseTimingCorrelation") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
except Exception as e:
    print(f"Error initializing Spark Session: {e}", file=sys.stderr)
    sys.exit(1)

print("Spark Session Initialized.")

# --- 2. Configuration and Data Loading ---
FILE_PATH = "data/mobile_game_inapp_purchases.csv"

try:
    df = spark.read.csv(FILE_PATH, header=True, inferSchema=True)
    print(f"Data loaded successfully. Total rows: {df.count()}")
except Exception as e:
    print(f"Error loading data from {FILE_PATH}: {e}", file=sys.stderr)
    spark.stop()
    sys.exit(1)

# --- 3. Data Prep: Filter to Purchasers and Derive Lifetime Proxy ---

# 3.1 Filter only players who have purchased (where timing is relevant)
df_purchasers = df.filter(col("InAppPurchaseAmount").isNotNull() & (col("InAppPurchaseAmount") > 0))

# If no purchasers, exit early
if df_purchasers.count() == 0:
    print("No purchasing players found in the dataset. Cannot perform purchase timing analysis.", file=sys.stderr)
    spark.stop()
    sys.exit(0)

# 3.2 Determine the Observation End Date (Latest recorded purchase date)
observation_end_date_str = df_purchasers.select(spark_max(col("LastPurchaseDate"))).collect()[0][0]
OBS_END_DATE = to_date(lit(observation_end_date_str), "yyyy-MM-dd")

# 3.3 Derive Player Lifetime Proxy (Total Days Since Install Proxy)
df_purchasers = df_purchasers.withColumn("LastPurchaseDate_dt", to_date(col("LastPurchaseDate"), "yyyy-MM-dd"))

df_purchasers = df_purchasers.withColumn(
    "Player_Lifetime_Proxy",
    datediff(OBS_END_DATE, col("LastPurchaseDate_dt")) + col("FirstPurchaseDaysAfterInstall")
)

# 3.4 Select final features, ensuring no nulls and valid numerical range
analysis_df = df_purchasers.select(
    col("FirstPurchaseDaysAfterInstall").alias("Purchase_Delay"),
    col("Player_Lifetime_Proxy").alias("Player_Lifetime")
).filter(
    col("Purchase_Delay").isNotNull() & (col("Purchase_Delay") >= 0) &
    col("Player_Lifetime").isNotNull() & (col("Player_Lifetime") > 0)
)

print(f"\nPurchaser data filtered. Total rows for analysis: {analysis_df.count()}")

# If no valid data for correlation, exit early
if analysis_df.count() == 0:
    print("No valid data points for purchase timing correlation after filtering. Cannot proceed.", file=sys.stderr)
    spark.stop()
    sys.exit(0)

# --- 4. Correlation Analysis (Methodology) ---

# 4.1 Assemble the vector for correlation calculation
feature_cols = ["Purchase_Delay", "Player_Lifetime"]
vector_col = "corr_features"
assembler = VectorAssembler(inputCols=feature_cols, outputCol=vector_col)
vector_df = assembler.transform(analysis_df).select(vector_col)

# 4.2 Compute the Pearson correlation matrix
try:
    matrix = Correlation.corr(vector_df, vector_col, method="pearson").collect()[0][0]
    purchase_timing_corr = matrix[0, 1]
except Exception as e:
    print(f"Error calculating correlation: {e}", file=sys.stderr)
    purchase_timing_corr = 0.0

print("\n--- Scenario 4b: Purchase Timing Correlation Results ---")
print(f"Pearson Correlation (Purchase Delay vs. Player Lifetime): {purchase_timing_corr:.4f}")


# --- 5. Visualization (Scatter Plot with Regression Line) ---

# Collect raw data to Pandas for Matplotlib visualization
plot_df = analysis_df.toPandas()

plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(10, 8))

# 1. Scatter Plot the raw data
ax.scatter(plot_df['Purchase_Delay'], plot_df['Player_Lifetime'],
           alpha=0.4,
           color='#800080',
           s=50,
           label='Individual Purchasers')

# 2. Add Regression Line (Overall Trend)
valid_data = plot_df[plot_df['Purchase_Delay'].notnull() & plot_df['Player_Lifetime'].notnull()]
if not valid_data.empty:
    # Fit a linear trend (degree 1 polynomial)
    z = np.polyfit(valid_data['Purchase_Delay'], valid_data['Player_Lifetime'], 1)
    p = np.poly1d(z)

    # Plot the line
    # Sort data for smooth line plot
    x_sorted = np.sort(valid_data['Purchase_Delay'])
    ax.plot(x_sorted, p(x_sorted),
            "-", # Solid line
            color='#008000', 
            linewidth=3,
            alpha=0.9,
            label=f'Linear Trend (Corr: {purchase_timing_corr:.4f})')

# 3. Add labels and title
ax.set_title('Player Lifetime vs. Delay of First Purchase (Scatter Plot)', fontsize=16)
ax.set_xlabel('First Purchase Delay After Install (Days)', fontsize=12)
ax.set_ylabel('Player Lifetime Proxy (Days)', fontsize=12)

# Set grid and legend
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='upper left')


# Save the plot
PLOT_FILENAME = "Scenario4_purchase_timing_scatter.png"
try:
    plt.savefig(PLOT_FILENAME, bbox_inches='tight')
    print(f"\nScatter Plot saved as {PLOT_FILENAME}")
except Exception as e:
    print(f"Error saving plot: {e}", file=sys.stderr)

print(f"\n")


# --- 6. Final Summary ---
print("\n--- Key Findings Summary (Purchase Timing Correlation) ---")
print(f"Pearson Correlation (Purchase Delay vs. Player Lifetime): {purchase_timing_corr:.4f}")

if purchase_timing_corr < -0.1:
    finding = "**Strong Negative Correlation (Buy Early, Live Longer).**"
    interpretation = "The Scatter Plot shows a downward slope, indicating that players who purchase earlier tend to have longer overall lifetimes. The first IAP acts as a commitment signal."
elif purchase_timing_corr > 0.1:
    finding = "**Positive Correlation (Buy Later, Live Longer).**"
    interpretation = "The Scatter Plot shows an upward slope, indicating that players who delay their purchase tend to have longer overall lifetimes. This suggests loyalty is established before the purchase is made."
else:
    finding = "**Weak or No Correlation.**"
    interpretation = "The data points are widely scattered and the regression line is nearly flat, indicating that the timing of the first purchase has little predictive power over the player's total longevity."

print(f"**Key Finding: {finding}**")
print(f"Interpretation: {interpretation}")
print("\nThis plot directly visualizes the strength and direction of the linear relationship between purchase timing and player lifetime.")


# Stop Spark Session
spark.stop()