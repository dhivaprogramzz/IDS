from pathlib import Path
import pandas as pd
import numpy as np


def load_excel(path: Path) -> pd.DataFrame:
    """Load an Excel file into a pandas DataFrame.

    Args:
        path: Path to the Excel file.

    Returns:
        DataFrame with the loaded data.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_excel(path, engine="openpyxl")
    return df


def inspect_dataset(df, max_rows: int = 5) -> dict:
    """Return a small inspection summary for the DataFrame.

    The returned dict contains shape, dtypes, head, and basic null counts.
    """
    summary = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "head": df.head(max_rows).to_dict(orient="list"),
        "null_counts": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "infinite_values": int(np.isinf(df.select_dtypes(include="number")).sum().sum()),
        "non_numeric_columns": df.select_dtypes(exclude="number").columns.tolist(),
    }
    return summary
