from src.data import movielens
from src.data.sequence import make_datasets
import pandas as pd
from src.models.model import GRModel, GRModelConfig
from src.training.train import load_checkpoint
from src.training import eval as ev

def main():
    df = pd.read_parquet("/home/mohit/torchrec/out.parquet")
    num_items = movielens.num_items(df)
    print(f"loaded {len(df):,} interactions | users={movielens.num_users(df):,} items={num_items:,}")

    max_len = 200
    n_val = 1
    n_test = 1

    _, _, test_ds = make_datasets(
        df,
        max_len=max_len,
        num_val=n_val,
        num_test=n_test
    )

    model = GRModel(GRModelConfig(zch_size=4000, eviction_interval=100))

    load_checkpoint("/home/mohit/torchrec/checkpoints/phase2_ml1m2.pt", model, opt=None, map_location="cuda")
    print("ckpt initialized")
    results = ev.evaluate(model, test_ds, device="cuda")
    print("\n=== hstu on test ===")
    for k, v in results.items():
        print(f"{k:>16}: {v:.4f}")

if __name__ == "__main__":
    main()