from src.data import movielens
from src.features.id_map import IdMap
from src.streaming.sequence_state import SequenceState
import redis
import time
import pandas as pd

def main():
    r = redis.Redis(host="localhost", port=6379, db=0)
    r.ping()

    # n = 0
    # l = ["seq:*", "idmap:*", "join:*"]
    # for pattern in l:
    #     batch = []
    #     for key in r.scan_iter(match=pattern, count=10_000):
    #         batch.append(key)
    #         if len(batch) >= 10_000:
    #             n += r.unlink(*batch)
    #             batch = []
    #     if batch:
    #         n += r.unlink(*batch)
    # return n
    
    t0 = time.time()
    df = pd.read_parquet("/home/mohit/torchrec/out.parquet")
    cutoff_quantile = 0.8
    cutoff = movielens.time_cutoff(df, cutoff_quantile)
    pre, post = movielens.split_at(df, cutoff)
    print(f"cutoff ts={cutoff} | pre={len(pre):,} post={len(post):,} interactions")

    n_u = IdMap(r, "user").seed_from_parquet(df)
    n_i = IdMap(r, "item").seed_from_parquet(df)
    print(f"idmaps seeded: users={n_u:,} items={n_i:,}")

    n_users, n_events = SequenceState(r).seed_histories(pre, users_per_pipeline=1000)
    print(f"seq:{{user}} seeded: {n_users:,} users, {n_events:,} events in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()