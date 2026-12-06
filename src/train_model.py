import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. Load dataset
# ==========================================

DATA_PATH = "data\landmarks.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("\nSamples per class:")
print(df["label"].value_counts())


# ==========================================
# 2. Separate features and labels
# ==========================================

X = df.drop("label", axis=1)
y = df["label"]

print("\nNumber of features:", X.shape[1])
print("Number of classes:", y.nunique())


# ==========================================
# 3. Split dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. Create Random Forest
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 5. Train model
# ==========================================

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training complete!")


# ==========================================
# 6. Make predictions
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 7. Evaluate model
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL RESULTS")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ==========================================
# 8. Save model
# ==========================================

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "sign_model.pkl"
)

joblib.dump(model, MODEL_PATH)

print("\n==============================")
print(f"Model saved to: {MODEL_PATH}")
print("==============================")