from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, lit, round
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- 1. Initialize Spark Session ---
try:
    spark = SparkSession.builder \
        .appName("Scenario2SegmentationAnalysis") \
        .config("spark.driver.memory", "4g") \
        .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.2.0") \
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

# --- 3. Data Cleaning (Ensure completeness of key segmentation columns) ---

# Impute missing values in the key behavioral columns for safety
df = df.fillna({
    "SessionCount": 0, # Assume 0 sessions if null
    "AverageSessionLength": 0.0, # Assume 0 length if null
    "SpendingSegment": "Unknown" # Label unknown segments
})

# Filter out the "Unknown" segment for cleaner visualization, 
# assuming 'Minnow', 'Dolphin', and 'Whale' are the key focus.
df_filtered = df.filter(col("SpendingSegment").isin("Minnow", "Dolphin", "Whale"))

# --- 4. Segmentation and Aggregation Methodology (Scenario 2) ---

SEGMENT_COLUMN = "SpendingSegment"

# Calculate descriptive statistics for the required behavioral metrics.
segment_analysis = df_filtered.groupBy(SEGMENT_COLUMN).agg(
    count(lit(1)).alias("TotalPlayers"),
    avg(col("SessionCount")).alias("AvgSessionCount"),
    avg(col("AverageSessionLength")).alias("AvgSessionLength_Mins"),
).sort(SEGMENT_COLUMN)

# Display the full results
print("\n--- Scenario 2: Behavioral Analysis by Spending Segment (Minnow, Dolphin, Whale) ---")
segment_analysis.show(truncate=False)

# Collect the Spark DataFrame results to a Pandas DataFrame for visualization
# This is a key step to bridge PySpark processing with Matplotlib plotting.
try:
    pandas_df = segment_analysis.toPandas()
    # Ensure the segments are in a logical order for the chart
    segment_order = ["Minnow", "Dolphin", "Whale"]
    pandas_df['SpendingSegment'] = pd.Categorical(pandas_df['SpendingSegment'], categories=segment_order, ordered=True)
    pandas_df = pandas_df.sort_values('SpendingSegment')
    print("\nData collected for visualization.")
except Exception as e:
    print(f"Error converting Spark DataFrame to Pandas: {e}", file=sys.stderr)
    spark.stop()
    sys.exit(1)

# --- 5. Visualization (Comparative Bar Chart) ---

segments = pandas_df['SpendingSegment']
avg_session_count = pandas_df['AvgSessionCount']
avg_session_length = pandas_df['AvgSessionLength_Mins']
total_players = pandas_df['TotalPlayers'] # Access TotalPlayers for labeling

x = np.arange(len(segments))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots(figsize=(10, 6))

# Plot Average Session Count
rects1 = ax.bar(x - width/2, avg_session_count, width, label='Avg. Session Count (Frequency)', color='#1f77b4')
# Plot Average Session Length
rects2 = ax.bar(x + width/2, avg_session_length, width, label='Avg. Session Length (Minutes)', color='#ff7f0e')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Metric Value')
ax.set_title('Comparative Behavioral Metrics by Spending Segment')
ax.set_xticks(x)
ax.legend(loc='upper right')
ax.grid(axis='y', linestyle='--', alpha=0.7)

# Helper function to attach a text label above each bar
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=8)

autolabel(rects1)
autolabel(rects2)

# --- Custom X-axis labels including Player Count (N) ---
new_x_labels = []
for i, segment in enumerate(segments):
    # Format count with comma separator for readability
    count_str = f"{int(total_players.iloc[i]):,}"
    # Create the new label: Segment Name + (N=Count)
    new_label = f"{segment}\n(N={count_str})"
    new_x_labels.append(new_label)

ax.set_xticklabels(new_x_labels)
# ------------------------------------------------------


fig.tight_layout()

# Save the plot to a file
PLOT_FILENAME = "Scenario2_behavioral_segment_comparison.png"
try:
    plt.savefig(PLOT_FILENAME)
    print(f"\nComparative Bar Chart saved as {PLOT_FILENAME}")
except Exception as e:
    print(f"Error saving plot: {e}", file=sys.stderr)

# Display the image location (This is a placeholder for the actual chart)
# The user will see the generated plot in the environment.
print(f"\n")

# --- 6. Data Interpretation Output (Summary from previous step) ---
# Collect the key results for a clean, non-Spark output summary
results_list = segment_analysis.filter((col(SEGMENT_COLUMN) == "Whale") | (col(SEGMENT_COLUMN) == "Minnow")).select(
    col(SEGMENT_COLUMN),
    round(col("AvgSessionCount"), 2).alias("Average_Frequency_(Count)"),
    round(col("AvgSessionLength_Mins"), 2).alias("Average_Length_(Mins)"),
).collect()

summary = {}
for row in results_list:
    summary[row[SEGMENT_COLUMN]] = {
        "AvgSessionCount": row["Average_Frequency_(Count)"],
        "AvgSessionLength": row["Average_Length_(Mins)"]
    }

minnow_freq = summary.get("Minnow", {}).get("AvgSessionCount", "N/A")
whale_freq = summary.get("Whale", {}).get("AvgSessionCount", "N/A")
minnow_len = summary.get("Minnow", {}).get("AvgSessionLength", "N/A")
whale_len = summary.get("Whale", {}).get("AvgSessionLength", "N/A")

print("\n--- Key Findings Summary ---")
print(f"Non-Spending Players (Minnows) - Avg Session Frequency (SessionCount): {minnow_freq}, Avg Session Length: {minnow_len} mins")
print(f"High-Value Players (Whales) - Avg Session Frequency (SessionCount): {whale_freq}, Avg Session Length: {whale_len} mins")


# Stop Spark Session
spark.stop()