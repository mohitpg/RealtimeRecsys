from src.streaming.joiner import Joiner, JoinerConfig
from src.streaming.transport import KafkaSource, KafkaSink
import signal
import redis

def main():
    jcfg = JoinerConfig()
    r = redis.Redis(host="localhost", port=6379, db=0)
    r.ping()

    source = KafkaSource("localhost:9092", [jcfg.features_topic, jcfg.actions_topic], group_id="joiner")
    joiner = Joiner(source, KafkaSink("localhost:9092"), r, jcfg)

    stop = {"flag": False}

    def _handle(signum, _frame) -> None:
        print(f"signal {signum}: stopping after the current batch ...")
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    print(f"joiner: {jcfg}")
    try:
        joiner.run(
            idle_exit_s=60,
            log_every_s=10,
            should_stop=lambda: stop["flag"],
        )
    finally:
        source.close()


if __name__ == "__main__":
    main()