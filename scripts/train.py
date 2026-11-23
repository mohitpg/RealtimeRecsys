from src.data import movielens
from src.data.sequence import make_datasets
from src.training.train import train, TrainConfig
import pandas as pd
from src.models.baseline import SASRec, SASRecConfig
from src.models.model import GRModel, GRModelConfig

def main():
    df = pd.read_parquet("/home/mohit/torchrec/out.parquet")
    num_items = movielens.num_items(df)
    print(f"loaded {len(df):,} interactions | users={movielens.num_users(df):,} items={num_items:,}")

    max_len = 200
    n_val = 1
    n_test = 1

    train_ds, val_ds, _ = make_datasets(
        df,
        max_len=max_len,
        num_val=n_val,
        num_test=n_test
    )
    print(f"datasets: train={len(train_ds)} val={len(val_ds)}")

    # model = SASRec(
    #     SASRecConfig(
    #         num_items=num_items,
    #         d=64,
    #         num_layers=2,
    #         num_heads=2,
    #         max_len=max_len,
    #         dropout=0.2,
    #     )
    # )
    model = GRModel(
        GRModelConfig(
            num_items=num_items
        )
    )
    train_cfg = TrainConfig(epochs=20, device="cuda", ckpt_path="checkpoints/phase0_ml1m2.pt")
    print(f"training {model} for {train_cfg.epochs} epochs on {train_cfg.device}")
    train(model, train_cfg, train_ds, val_set=val_ds)


if __name__ == "__main__":
    main()




