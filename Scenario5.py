from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, avg, lit, round, when, count
import sys
import matplotlib.pyplot as plt
import numpy as np

# --- 1. Initialize Spark Session ---
try:
    spark = SparkSession.builder \
        .appName("Scenario5GeoDevicePerformance") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
except Exception as e:
    print(f"Error initializing Spark Session: {e}", file=sys.stderr)
    sys.exit(1)

print("Spark Session Initialized.")

# --- 2. Configuration and Data Loading ---
FILE_PATH = "data/mobile_game_inapp_purchases.csv"
TOP_N_COUNTRIES = 5 # Required: Focus on Top 5 countries

try:
    df = spark.read.csv(FILE_PATH, header=True, inferSchema=True)
    print(f"Data loaded successfully. Total rows: {df.count()}")
except Exception as e:
    print(f"Error loading data from {FILE_PATH}: {e}", file=sys.stderr)
    spark.stop()
    sys.exit(1)

# --- 3. Data Cleaning and Preparation ---

# Clean and unify purchase amount and session count
df_cleaned = df.withColumn(
    "IAP_Amount_Numeric",
    when(col("InAppPurchaseAmount").isNull(), 0.0).otherwise(col("InAppPurchaseAmount")).cast("double")
).withColumn(
    "SessionCount_Numeric",
    when(col("SessionCount").isNull(), 0).otherwise(col("SessionCount")).cast("integer")
)

# Filter for the main variables, including all countries and devices
# Filter to include only rows with actual purchases for accurate Total Purchase Amount calculation
analysis_df = df_cleaned.select("Country", "Device", "IAP_Amount_Numeric", "SessionCount_Numeric").filter(
    col("Country").isNotNull() & col("Device").isin("iOS", "Android") & (col("IAP_Amount_Numeric") > 0)
)


# --- 4. Identify Top N Countries (by Total Revenue) ---

# Calculate total revenue per country (Used for sorting and identifying Top N)
country_revenue = analysis_df.groupBy("Country").agg(
    spark_sum("IAP_Amount_Numeric").alias("TotalCountryRevenue")
).orderBy(col("TotalCountryRevenue").desc())

# Get the list of the top N countries
top_countries_list = [row.Country for row in country_revenue.limit(TOP_N_COUNTRIES).collect()]
print(f"\nTop {TOP_N_COUNTRIES} Countries by Total Revenue: {top_countries_list}")


# --- 5. Multi-dimensional Aggregation (Methodology) ---

# Required: Calculate TOTAL Purchase Amount across ALL countries
geo_device_summary = analysis_df.groupBy("Country", "Device").agg(
    # *** Using SUM (Total Purchase Amount) ***
    round(spark_sum(col("IAP_Amount_Numeric")), 2).alias("TotalPurchaseAmount"),
    round(avg("SessionCount_Numeric"), 2).alias("AvgSessionCount"),
    count(lit(1)).alias("PlayerCount")
).orderBy(col("Country"), col("Device"))

print("\n--- Scenario 5: Geographic and Device Performance Summary (All Countries - Total Purchase) ---")
geo_device_summary.show(5, truncate=False)


# --- 6. Visualization (Stacked Bar Chart: Total Purchase Amount across ALL Countries) ---

# Collect data to Pandas
plot_df = geo_device_summary.toPandas()

# Pivot the data for the stacked bar chart
plot_pivot = plot_df.pivot_table(
    index='Country',
    columns='Device',
    values='TotalPurchaseAmount', # Use Total Purchase Amount
    fill_value=0 # Use 0 for countries with no data on a platform
)

# Sort the index based on the overall Total Purchase Amount for clear visual hierarchy
plot_pivot['OverallSum'] = plot_pivot.sum(axis=1)

# *** New: Calculate percentage contributions for annotation ***
plot_pivot['iOS_Pct'] = (plot_pivot['iOS'] / plot_pivot['OverallSum']) * 100
plot_pivot['Android_Pct'] = (plot_pivot['Android'] / plot_pivot['OverallSum']) * 100

# Sort DESC for vertical plot (highest bars on the left)
plot_pivot = plot_pivot.sort_values(by='OverallSum', ascending=False).drop(columns=['OverallSum'])

# --- Color Definition for Highlighting ---
# Top 5 Colors 
IOS = '#0070C0'     # Strong Apple Blue
ANDROID = '#00C957' # Strong Android Green
EDGE_COLOR = None


# Create the Stacked Bar Chart (Vertical)
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(16, 8))
x_indices = np.arange(len(plot_pivot.index))

# Define the base colors for plotting 
def get_colors(device_name):
    color_list = []
    for c in plot_pivot.index:
        if device_name == 'iOS':
            color_list.append(IOS)
        else:
            color_list.append(ANDROID)
    return color_list

# Matplotlib plotting helper function
def plot_stacked_bar(ax, data, colors, bottom=None, device_name=''):
    bars = ax.bar(data.index, data.values,
                  bottom=bottom,
                  color=colors,
                  edgecolor=EDGE_COLOR,
                  linewidth=0,
                  label=device_name)

    # --- ANNOTATION LOGIC FOR PERCENTAGES (ONLY FOR TOP 5) ---
    if device_name == 'iOS':
        percent_col = 'iOS_Pct'
    else:
        percent_col = 'Android_Pct'

    for i, bar in enumerate(bars):
        country = plot_pivot.index[i]
        height = bar.get_height()
        bottom_val = bar.get_y()
        center_y = bottom_val + height / 2

        percentage = plot_pivot.loc[country, percent_col]

        # Only annotate if the segment is large enough to show text
        if height > 0 and percentage > 5:
            ax.annotate(f'{percentage:.0f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, center_y),
                        ha='center', va='center',
                        fontsize=12,
                        fontweight='bold',
                        color='white') # Use white text for contrast

    return bars

# Plot the iOS contribution (bottom segment)
ios_colors = get_colors('iOS')
ios_bars = plot_stacked_bar(ax, plot_pivot['iOS'], ios_colors, device_name='iOS')

# Plot the Android contribution (top segment, stacked on iOS)
android_colors = get_colors('Android')
android_bars = plot_stacked_bar(ax, plot_pivot['Android'], android_colors, bottom=plot_pivot['iOS'], device_name='Android')


# --- Annotation Logic (Show Total Sum for Top 5) ---
for i, country in enumerate(plot_pivot.index):
    if country in top_countries_list:
        total_sum = plot_pivot.iloc[i]['iOS'] + plot_pivot.iloc[i]['Android']

        # Annotate the TOTAL purchase amount above the bar
        ax.annotate(f'Total:\n${total_sum:,.0f}', # Use comma formatting for large numbers
                    xy=(x_indices[i], total_sum),
                    xytext=(0, 5),  # 5 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=9,
                    fontweight='bold',
                    color='darkred') # Use dark red for annotation contrast

# -------------------------

# Add labels and title
ax.set_title(f'Total Purchase Amount by Device Contribution (Top {TOP_N_COUNTRIES} Markets Highlighted)', fontsize=16)
ax.set_xlabel('Country (Sorted by Overall Total Purchase Amount)', fontsize=12)
ax.set_ylabel('Total Purchase Amount Contribution ($)', fontsize=12)
ax.set_xticks(x_indices)
ax.set_xticklabels(plot_pivot.index, rotation=60, ha='right', fontsize=10) # Rotate labels

# Format Y-axis ticks to display comma separators
ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))

# Custom Legend
ax.legend(title='Device Contribution', loc='upper right')
plt.tight_layout()

# Save the plot
PLOT_FILENAME = "Scenario5_geo_device_grouped_bar_chart.png"
try:
    plt.savefig(PLOT_FILENAME)
    print(f"\nStacked Bar Chart saved as {PLOT_FILENAME}")
except Exception as e:
    print(f"Error saving plot: {e}", file=sys.stderr)

print(f"\n")


# --- 7. Final Summary ---
# Find the highest performer overall (This will be the highest total revenue segment)
# Find the max value in the TotalPurchaseAmount column from the original summary dataframe
top_performer = geo_device_summary.orderBy(col("TotalPurchaseAmount").desc()).limit(1).collect()[0]

print("\n--- Key Findings Summary (Geographic & Device Performance - Total Revenue) ---")
print("The analysis uses **Total Purchase Amount** to measure the overall market value of each segment.")
print(f"The chart is a Stacked Bar Chart that clearly shows the contribution of iOS vs. Android. Top {TOP_N_COUNTRIES} markets are visually highlighted with strong colors.")
print(f"**NEW INSIGHT:** Platform revenue percentages are now annotated directly on the stacked bars for the Top {TOP_N_COUNTRIES} countries, showing the exact platform reliance (e.g., 60% iOS vs 40% Android).")
print(f"1. **Highest Value Segment (Total Revenue):** {top_performer['Country']} on {top_performer['Device']} generated the maximum single total revenue of ${top_performer['TotalPurchaseAmount']:.2f}.")
print("2. **Strategic Insight:** This view allows comparison of total market size (bar height) and platform split (segment size) within the highest-revenue countries.")

# Stop Spark Session
spark.stop()