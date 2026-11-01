from src.data import movielens
import pandas as pd

dataset = "ml-1m"

rawdf = movielens.load_raw(dataset=dataset)
df = movielens.preprocess(rawdf=rawdf)
print(movielens.stats(df))
df.to_parquet("out.parquet", index=False)
