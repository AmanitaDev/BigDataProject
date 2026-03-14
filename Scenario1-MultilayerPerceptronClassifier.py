import numpy as np
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler, OneHotEncoder, Imputer
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql.functions import col, when
from pyspark.mllib.evaluation import MulticlassMetrics
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
FILE_PATH = 'data/mobile_game_inapp_purchases.csv'
TARGET_COLUMN = 'SpendingSegment'
RANDOM_STATE_SEED = 42

# --- 1. Initialize Spark Session (omitted for brevity) ---
print("Initializing Spark Session...")
spark = SparkSession.builder.appName("SparkDeepLearningClassifier").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# --- 2. Load Data (omitted for brevity) ---
df_spark = spark.read.csv(FILE_PATH, header=True, inferSchema=True)

# --- 3. Clean and Prepare Data (omitted for brevity) ---
df_spark = df_spark.drop('UserID', 'LastPurchaseDate', 'Country')
numerical_features = [f.name for f in df_spark.schema.fields if f.dataType.typeName() in ('integer', 'double') and f.name != TARGET_COLUMN]
categorical_features = [f.name for f in df_spark.schema.fields if f.dataType.typeName() == 'string' and f.name != TARGET_COLUMN]
imputed_numerical_features = [f'{feature}_imputed' for feature in numerical_features]
mean_imputer = Imputer(inputCols=numerical_features, outputCols=imputed_numerical_features, strategy="mean")
for feature in categorical_features:
    df_spark = df_spark.withColumn(feature, when(col(feature).isNull(), "missing").otherwise(col(feature)))
indexer_target = StringIndexer(inputCol=TARGET_COLUMN, outputCol="label", handleInvalid="skip")
indexer = StringIndexer(inputCols=categorical_features, outputCols=[f"{feature}_indexed" for feature in categorical_features], handleInvalid="keep")
encoder = OneHotEncoder(inputCols=[f"{feature}_indexed" for feature in categorical_features], outputCols=[f"{feature}_encoded" for feature in categorical_features], handleInvalid="keep")
scaler_assembler = VectorAssembler(inputCols=imputed_numerical_features, outputCol="numerical_features_vector")
scaler = StandardScaler(inputCol="numerical_features_vector", outputCol="scaled_numerical_features", withStd=True, withMean=True)
assembler = VectorAssembler(inputCols=[f"{feature}_encoded" for feature in categorical_features] + ["scaled_numerical_features"], outputCol="features")

# --- 5. Determine the Input Layer Size ---
(trainingData, testData) = df_spark.randomSplit([0.8, 0.2], seed=RANDOM_STATE_SEED)
preprocessing_pipeline = Pipeline(stages=[mean_imputer, indexer_target, indexer, encoder, scaler_assembler, scaler, assembler])
preprocessorModel = preprocessing_pipeline.fit(trainingData)
input_dim = len(preprocessorModel.transform(trainingData).select("features").first().features)
label_names = preprocessorModel.stages[1].labels
num_classes = len(label_names)
layers = [input_dim, 64, 32, num_classes]
mlpc = MultilayerPerceptronClassifier(maxIter=50, layers=layers, blockSize=128, seed=RANDOM_STATE_SEED, labelCol="label", featuresCol="features")

# --- 6 & 7. Build and Train ---
final_pipeline = Pipeline(stages=[mean_imputer, indexer_target, indexer, encoder, scaler_assembler, scaler, assembler, mlpc])
print("\nStarting final model training on Spark...")
pipelineModel = final_pipeline.fit(trainingData)
print("Training complete.")
 

# --- 8. Evaluate the Model (Detailed Report) ---
print("\nEvaluating model on test data...")
predictions = pipelineModel.transform(testData)
evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
accuracy = evaluator.evaluate(predictions)
print(f"\n--- Model Performance on Test Set (Spark MLPC) ---")
print(f"Test Accuracy: {accuracy:.4f}")

predictionAndLabels = predictions.select("prediction", "label").rdd.map(lambda row: (float(row.prediction), float(row.label)))
metrics = MulticlassMetrics(predictionAndLabels)

cm = metrics.confusionMatrix().toArray()
total_samples = cm.sum()

# Initialize list to hold data for table image
report_data = []

print("\n--- Detailed Multi-Class Classification Report (Printed to console) ---")
print("Class | Precision | Recall | F1-Score | OVR-Accuracy")
print("---------------------------------------------------")
for i, label in enumerate(label_names):
    precision = metrics.precision(float(i))
    recall = metrics.recall(float(i))
    f1Score = metrics.fMeasure(float(i))
    accuracy = metrics.accuracy

    TP = cm[i, i]
    row_sum = cm[i, :].sum()
    col_sum = cm[:, i].sum()

    FN = row_sum - TP
    FP = col_sum - TP
    TN = total_samples - (TP + FP + FN)

    ovr_accuracy = (TP + TN) / total_samples

    # Print to console
    print(f"{label:<5} | {precision:.4f} | {recall:.4f} | {f1Score:.4f} | {accuracy:.4f} | {ovr_accuracy:.4f}")

    # Collect data for image plot
    report_data.append([
        label,
        f"{precision:.4f}",
        f"{recall:.4f}",
        f"{f1Score:.4f}",
        f"{accuracy:.4f}",
        f"{ovr_accuracy:.4f}"
    ])

# --- 8.5. Plot Classification Report Table (NEW SECTION) ---
print("\nGenerating Classification Report Table Image...")

fig, ax = plt.subplots(figsize=(10, num_classes * 0.5))
ax.axis('off') # Hide axes

table_headers = ["Class", "Precision", "Recall", "F1-Score", "Accuracy" , "OVR-Accuracy"]

# Create the table
table = ax.table(
    cellText=report_data,
    colLabels=table_headers,
    loc='center',
    cellLoc='center'
)

# Styling
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.2)

plt.title("Detailed Multi-Class Classification Report", y=1.0)

report_filename = "Scenario1_classification_report_table.png"
plt.savefig(report_filename, bbox_inches='tight', dpi=300)
print(f"Classification Report Table saved to {report_filename}")


# --- 9. Plot Confusion Matrix (omitted details for brevity) ---
print("\nGenerating Normalized Confusion Matrix Plot...")

cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(10, 8))
sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues", xticklabels=label_names, yticklabels=label_names)
plt.title("Normalized Confusion Matrix (Row-wise Recall Percentages)")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
confusion_matrix_filename = "Scenario1_confusion_matrix_normalized.png"
plt.savefig(confusion_matrix_filename)
print(f"Normalized Confusion Matrix saved to {confusion_matrix_filename}")

spark.stop()