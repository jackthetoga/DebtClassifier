import numpy as np
from pathlib import Path
import pandas as pd
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "src" / "data" / "processed"

def load_split(name: str):
    df = pd.load_csv(DATA_DIR / name)
    y = df.pop("target")
    X = df.select_dtypes(include=[np.number])
    return X, y




X_train, y_train = load_split("train")
X_val, y_val = load_split("val")
X_test, y_test = load_split("test")
