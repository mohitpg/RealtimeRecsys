from src.serving.param_sync import ParamSync
from src.serving.store import ServingStore
from src.training.train import load_checkpoint
from src.training.online import OnlineTrainer
from src.training.optimizer import build_optimizer
from src.models.model import GRModel, GRModelConfig
from src.streaming.transport import KafkaSource
import redis
import signal

def main():
    model = GRModel(GRModelConfig(zch_size=4000, eviction_interval=100)).to("cuda")
    opt = build_optimizer(model, lr=0.0005, weight_decay=0.01, sparse_optimizer="adagrad", sparse_lr=0.05)
    load_checkpoint("/home/mohit/torchrec/checkpoints/phase2_ml1m2.pt", model, opt, map_location="cuda")
    print("warm start")

    run_id = "online1"
    r = redis.Redis(host="localhost", port=6379, db=0)
    r.ping()
    store = ServingStore(redis=r,run_id=run_id)
    store.clear()

    sync = ParamSync(
        model=model,
        store=store,
        dense_dir=f"artifacts/serving/{run_id}",
        log_path=f"results/phase2/{run_id}/sync.jsonl",
    )
    sync.export_full()
    print(f"version 0 exported: {sync.last}")

    trainer = OnlineTrainer(
        model=model,
        opt=opt,
        sync=sync,
        online=True,
        batch_size=128,
        grad_clip=1.0,
        max_len=200,
        sparse_interval_s=3600,
        dense_interval_s=86400,
        device="cuda",
    )

    stop = {"flag": False}

    def _handle(signum, _frame) -> None:
        print(f"signal {signum}: stopping after the current batch ...")
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    source = KafkaSource("localhost:9092", ["examples"], group_id="trainer-online1", start="beginning")
    print(f"run online1: sparse={trainer.sparse_interval_s}s dense={trainer.dense_interval_s}s")

    try:
        trainer.run(source=source, should_stop=lambda: stop["flag"])
    finally:
        source.close()


if __name__ == "__main__":
    main()


