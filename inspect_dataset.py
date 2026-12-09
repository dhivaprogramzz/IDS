from pathlib import Path
import pandas as pd

dataset_path = Path("dataset/IDS2025.xlsx")

# Check Excel sheet names
excel_file = pd.ExcelFile(dataset_path)

print("\nSHEET NAMES:")
print(excel_file.sheet_names)

# Load the first sheet
df = pd.read_excel(dataset_path)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nCOLUMNS WITH FEW UNIQUE VALUES:")
for column in df.columns:
    unique_count = df[column].nunique(dropna=False)

    if unique_count <= 20:
        print(f"\n{column}")
        print(df[column].value_counts(dropna=False).head(20))