
# ==========================================
# HAND GESTURE RECOGNITION - MODEL TRAINING
# Random Forest Classifier
# ==========================================

# 1. IMPORT LIBRARIES

import pandas as pd
import joblib # type: ignore

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# 2. DEFINE FILE PATHS

# Locate the root project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Locate the dataset
DATA_FILE = PROJECT_DIR / "data" / "gesture_data.csv"

# Define where the trained model will be saved
MODEL_FILE = PROJECT_DIR / "models" / "gesture_model.pkl"


# 3. LOAD DATASET

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Dataset loaded: {df.shape[0]} samples")


# 4. CHECK DATA QUALITY

# Check for missing values
has_any_missing = df.isna().values.any()

if has_any_missing:
    print("WARNING: Dataset contains missing values!")
    print(df.isna().sum()[df.isna().sum() > 0])
else:
    print("No missing values found.")

# Define the expected landmark columns
expected_features = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ("x", "y")
]

# Check that all expected landmark columns exist
missing_columns = set(expected_features) - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing landmark columns: {missing_columns}")

print("All 42 landmark columns found!")


# 5. SEPARATE FEATURES AND LABELS

# X = numerical landmark coordinates
# y = gesture labels

X = df[expected_features]
y = df["label"]

print("\nFeatures and labels separated.")
print("Feature dimensions:", X.shape)
print("Label dimensions:", y.shape)


# 6. SPLIT DATA INTO TRAINING, VALIDATION, AND TESTING

# Preserve the original HaGRID dataset splits

train_data = df[df["split"] == "train"]
val_data = df[df["split"] == "val"]
test_data = df[df["split"] == "test"]

# Training data
X_train = train_data[expected_features]
y_train = train_data["label"]

# Validation data
X_val = val_data[expected_features]
y_val = val_data["label"]

# Testing data
X_test = test_data[expected_features]
y_test = test_data["label"]

print("\nDataset splits:")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# 7. CREATE RANDOM FOREST CLASSIFIER

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

print("\nRandom Forest model created.")


# 8. TRAIN THE MODEL

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training complete!")


# 9. VALIDATE THE MODEL

print("\n========== VALIDATION RESULTS ==========")

# Predict gestures using validation data
val_predictions = model.predict(X_val)

# Calculate validation accuracy
val_accuracy = accuracy_score(y_val, val_predictions)

print(f"Validation Accuracy: {val_accuracy:.4f}")

# Display precision, recall, and F1-score
print("\nClassification Report:")
print(classification_report(y_val, val_predictions))


# 10. TEST THE MODEL

print("\n========== TEST RESULTS ==========")

# Predict gestures using unseen test data
test_predictions = model.predict(X_test)

# Calculate test accuracy
test_accuracy = accuracy_score(y_test, test_predictions)

print(f"Test Accuracy: {test_accuracy:.4f}")

# Display classification metrics
print("\nClassification Report:")
print(classification_report(y_test, test_predictions))


# 11. DISPLAY CONFUSION MATRIX

print("\n========== CONFUSION MATRIX ==========")

labels = ["FIST", "OPEN PALM", "POINT", "THUMBS UP", "VICTORY"]

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels
)

print(pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
))


# 12. SAVE TRAINED MODEL

print("\nSaving trained model...")

# Create models directory if it doesn't exist
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

# Save the trained Random Forest
joblib.dump(model, MODEL_FILE)

print("\nModel successfully saved!")
print("Saved to:", MODEL_FILE)


# ==========================================
# END OF TRAINING SCRIPT
# ==========================================


# NOTES:
# joblib.dump(model, MODEL_FILE) saves the model
# model = joblib.load(MODEL_FILE) loads the model

# COLUMN INFO:
# split           str
# image_id        str
# label           str
# x0          float64
# y0          float64
# x1          float64
# y1          float64
# x2          float64
# y2          float64
# x3          float64
# y3          float64
# x4          float64
# y4          float64
# x5          float64
# y5          float64
# x6          float64
# y6          float64
# x7          float64
# y7          float64
# x8          float64
# y8          float64
# x9          float64
# y9          float64
# x10         float64
# y10         float64
# x11         float64
# y11         float64
# x12         float64
# y12         float64
# x13         float64
# y13         float64
# x14         float64
# y14         float64
# x15         float64
# y15         float64
# x16         float64
# y16         float64
# x17         float64
# y17         float64
# x18         float64
# y18         float64
# x19         float64
# y19         float64
# x20         float64
# y20         float64
# dtype: object