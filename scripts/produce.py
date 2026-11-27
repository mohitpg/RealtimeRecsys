from src.data import movielens
from src.streaming.producers import ReplayProducer, replay_events
from src.streaming.transport import KafkaSink
import pandas as pd

def main():
    df = pd.read_parquet("/home/mohit/torchrec/out.parquet")
    rate = 0
    lag = 3600
    cutoff_quantile = 0.8
    seed = 0
    cutoff = movielens.time_cutoff(df, cutoff_quantile)
    _, post = movielens.split_at(df, cutoff)
    post = post.sort_values(["ts", "user_id", "item_id"], kind="stable").reset_index(drop=True)
    print(f"cutoff ts={cutoff} | replaying {len(post):,} post-cutoff ratings (lag mean {lag}s, rate {rate or 'max'} msg/s)")

    topics = {"features":"features", "actions":"actions", "examples":"examples"}
    producer = ReplayProducer(
        KafkaSink("localhost:9092"),
        features_topic=topics["features"],
        actions_topic=topics["actions"],
        rate=rate
    )
    stats = producer.run(replay_events(post, lag, seed))
    print(f"done: features={stats.features:,} actions={stats.actions:,} event ts [{stats.first_ts}, {stats.last_ts}] in {stats.wall_s:.1f}s")


if __name__ == "__main__":
    main()