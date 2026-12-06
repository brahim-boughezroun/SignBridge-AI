import pandas as pd


INPUT_FILE = "data/landmarks.csv"


# Read the CSV WITHOUT treating the first row as a header
df = pd.read_csv(INPUT_FILE, header=None)

print("Rows before fixing:", len(df))
print("Columns:", len(df.columns))


# Build the correct header
columns = ["label"]

for i in range(21):
    columns.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])


# Check that every row has 64 values
if len(df.columns) != 64:
    raise ValueError(
        f"Expected 64 columns, but found {len(df.columns)}"
    )


# Apply the correct column names
df.columns = columns


# Save the corrected dataset
df.to_csv(INPUT_FILE, index=False)


print("\n✅ Dataset fixed!")
print("Shape:", df.shape)

print("\nSamples per class:")
print(df["label"].value_counts())

print("\nMissing values:", df.isna().sum().sum())