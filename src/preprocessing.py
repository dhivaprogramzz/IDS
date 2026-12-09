import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame, target_column: str = "newLabel") -> pd.DataFrame:
    """
    Clean the IDS2025 dataset.

    Steps:
    1. Normalize column names.
    2. Remove exact duplicate rows.
    3. Replace infinite values with NaN.
    4. Handle missing values.
    5. Remove constant feature columns.
"""

    df = df.copy()

    # 1. Normalize column names
    df.columns = [str(col).strip() for col in df.columns]

    # 2. Remove exact duplicate rows (safe before split)
    original_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    print(f"Original rows: {original_rows}")
    print(f"Rows after removing duplicates: {len(df)}")
    print(f"Duplicate rows removed: {original_rows - len(df)}")

    # 3. Replace infinity with NaN for numeric columns (safe)
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    inf_count = np.isinf(df[numeric_columns]).sum().sum()

    if inf_count > 0:
        print(f"Infinite values found: {inf_count}")
        df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    else:
        print("No infinite values found.")

    # 4. Remove constant feature columns (safe)
    constant_columns = []
    for col in df.columns:
        if col == target_column:
            continue
        if df[col].nunique(dropna=False) <= 1:
            constant_columns.append(col)

    if constant_columns:
        print("\nConstant columns removed:")
        for col in constant_columns:
            print(f" - {col}")
        df = df.drop(columns=constant_columns)
    else:
        print("No constant feature columns found.")

    print(f"\nFinal dataset shape: {df.shape}")

    return df


def prepare_features_and_target(
    df: pd.DataFrame,
    target_column: str
):
    """
    Separate the dataset into features (X) and target (y).
    """

    if target_column not in df.columns:
        raise KeyError(
            f"Target column '{target_column}' not found in dataframe"
        )

    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()

    print("\nFeature matrix shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nClasses:")
    for class_name in y.value_counts().index:
     print(class_name)

    return X, y