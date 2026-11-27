import numpy as np
import pandas as pd

THRESHOLD = 3.5
COLUMNS = ["user_id", "item_id", "raw_user_id", "raw_item_id", "label", "ts"]

def load_raw(dataset: str) -> pd.DataFrame:
    if dataset=="ml-1m":
        df = pd.read_csv(
            "ml-1m/ratings.dat",
            sep="::",
            engine="python",
            header=None,
            names=["raw_user_id", "raw_item_id", "rating", "ts"]
        )

    elif dataset == "ml-20m":
        df = pd.read_csv("ratings.csv").rename(
            columns={"userId": "raw_user_id", "movieId": "raw_item_id", "timestamp": "ts"}
        )
    df["rating"] = df["rating"].astype(np.float32)
    df["ts"] = df["ts"].astype(np.int64)
    return df

def mapping(col: pd.Series) -> pd.Series:
    vocab = np.sort(col.unique())
    newid = np.arange(1, len(vocab) + 1, dtype=np.int32)
    mapp = pd.Series(newid, index=vocab)
    return col.map(mapp).astype(np.int32)

def preprocess(rawdf: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    df = rawdf.copy()
    df["user_id"] = mapping(df["raw_user_id"])
    df["item_id"] = mapping(df["raw_item_id"])
    df["label"] = (df["rating"] >= threshold).astype(np.int8)
    df = df.sort_values(["user_id", "ts", "item_id"], kind="stable").reset_index(drop=True)
    return df[COLUMNS]

def num_users(df: pd.DataFrame) -> int:
    return int(df["user_id"].max())

def num_items(df: pd.DataFrame) -> int:
    return int(df["item_id"].max())

def stats(df: pd.DataFrame) -> dict:
    return {
        "num_interactions": int(len(df)),
        "num_users": num_users(df),
        "num_items": num_items(df),
    }

def time_cutoff(df: pd.DataFrame, quantile: float) -> int:
    return int(np.quantile(df["ts"].to_numpy(), quantile, method="lower"))


def split_at(df: pd.DataFrame, cutoff_ts: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = df["ts"].to_numpy() <= cutoff_ts
    return df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)