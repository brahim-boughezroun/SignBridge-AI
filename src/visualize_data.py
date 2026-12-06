import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ==========================================
# Configuration
# ==========================================

DATA_PATH = "data/landmarks.csv"
OUTPUT_DIR = "data/visualizations"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 1. Load dataset
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# Make sure the dataset has the expected structure
if "label" not in df.columns:
    raise ValueError(
        "ERROR: 'label' column not found.\n"
        "Run fix_dataset.py first."
    )

print("\nSamples per class:")
print(df["label"].value_counts())


# ==========================================
# 2. Separate features and labels
# ==========================================

X = df.drop("label", axis=1)
y = df["label"]

print("\nNumber of features:", X.shape[1])
print("Number of classes:", y.nunique())

print("\nMissing values:", X.isna().sum().sum())


# ==========================================
# 3. TRAIN / TEST SPLIT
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
# VISUALIZATION 1
# Class Distribution
# ==========================================

plt.figure(figsize=(8, 5))

class_counts = y.value_counts()

plt.bar(
    class_counts.index,
    class_counts.values
)

plt.title("SignBridge AI - Class Distribution")
plt.xlabel("Sign")
plt.ylabel("Number of Samples")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "01_class_distribution.png"
    ),
    dpi=150
)

plt.show()


# ==========================================
# VISUALIZATION 2
# Hand Landmark Examples
# ==========================================

# MediaPipe hand connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# Take one example from each class
for label in sorted(y.unique()):

    sample = df[df["label"] == label].iloc[0]

    x = np.array([
        sample[f"x{i}"]
        for i in range(21)
    ])

    y_coords = np.array([
        sample[f"y{i}"]
        for i in range(21)
    ])

    plt.figure(figsize=(6, 6))

    # Draw connections
    for start, end in CONNECTIONS:
        plt.plot(
            [x[start], x[end]],
            [y_coords[start], y_coords[end]]
        )

    # Draw landmarks
    plt.scatter(
        x,
        y_coords,
        s=50
    )

    # Add landmark numbers
    for i in range(21):
        plt.text(
            x[i],
            y_coords[i],
            str(i),
            fontsize=8
        )

    plt.title(f"Hand Landmark Structure - {label}")
    plt.xlabel("X")
    plt.ylabel("Y")

    # Image coordinates go downward
    plt.gca().invert_yaxis()

    plt.axis("equal")
    plt.grid(True, alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"02_landmarks_{label}.png"
        ),
        dpi=150
    )

    plt.show()


# ==========================================
# VISUALIZATION 3
# PCA: 63D → 2D
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

pca = PCA(n_components=2)

X_train_pca = pca.fit_transform(
    X_train_scaled
)

explained_variance = (
    pca.explained_variance_ratio_
)

print("\nPCA explained variance:")
print(
    f"PC1: {explained_variance[0] * 100:.2f}%"
)

print(
    f"PC2: {explained_variance[1] * 100:.2f}%"
)

print(
    f"Total: {explained_variance.sum() * 100:.2f}%"
)


plt.figure(figsize=(9, 7))

for label in sorted(y_train.unique()):

    mask = y_train.values == label

    plt.scatter(
        X_train_pca[mask, 0],
        X_train_pca[mask, 1],
        label=label,
        alpha=0.6
    )


plt.title(
    "SignBridge AI - Training Data PCA"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.legend()
plt.grid(True, alpha=0.2)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "03_pca_2d.png"
    ),
    dpi=150
)

plt.show()


# ==========================================
# VISUALIZATION 4
# Selected Feature Distributions
# ==========================================

selected_features = [
    "x0",
    "y0",
    "x4",
    "y4",
    "x8",
    "y8",
    "x12",
    "y12",
    "x20",
    "y20"
]


for feature in selected_features:

    plt.figure(figsize=(8, 5))

    data = []

    labels = sorted(y.unique())

    for label in labels:

        values = df[
            df["label"] == label
        ][feature].values

        data.append(values)

    plt.boxplot(
        data,
        labels=labels
    )

    plt.title(
        f"Feature Distribution: {feature}"
    )

    plt.xlabel("Sign")
    plt.ylabel(feature)

    plt.grid(True, alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"04_distribution_{feature}.png"
        ),
        dpi=150
    )

    plt.show()


# ==========================================
# VISUALIZATION 5
# Correlation Heatmap
# ==========================================

correlation = X_train.corr()

plt.figure(figsize=(12, 10))

plt.imshow(
    correlation,
    aspect="auto",
    interpolation="nearest",
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(
    label="Correlation"
)

plt.title(
    "SignBridge AI - Feature Correlation"
)

plt.xlabel("Features")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "05_correlation_heatmap.png"
    ),
    dpi=150
)

plt.show()


# ==========================================
# Finished
# ==========================================

print("\n================================")
print("EDA COMPLETE")
print("================================")

print(
    f"Visualizations saved in: {OUTPUT_DIR}"
)