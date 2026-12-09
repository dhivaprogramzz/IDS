import pandas as pd

df = pd.read_excel("D:/IDS_Project/dataset/IDS2025.xlsx")

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nLabels:")
print(df["Label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())