from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    topic: str
    key: str | None
    value: str
    offset: int
    partition: int = 0


class KafkaSource:
    def __init__(self, bootstrap: str, topics, group_id: str, start: str = "committed") -> None:
        from confluent_kafka import Consumer, TopicPartition

        self._TP = TopicPartition
        self.topics = list(topics)
        self.consumer = Consumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": group_id,
                "enable.auto.commit": False,
                "enable.auto.offset.store": False,
                "auto.offset.reset": "earliest",
            }
        )
        meta = self.consumer.list_topics(timeout=10)
        for t in self.topics:
            if t not in meta.topics:
                raise RuntimeError(f"topic {t!r} does not exist; run scripts/kafka_init.py")
            if len(meta.topics[t].partitions) != 1:
                raise RuntimeError(f"topic {t!r} must have exactly 1 partition")

        committed = {}
        if start == "committed":
            tps = self.consumer.committed([TopicPartition(t, 0) for t in self.topics], timeout=10)
            committed = {tp.topic: tp.offset for tp in tps}
        self._next: dict[str, int] = {}
        for t in self.topics:
            off = committed.get(t, -1)  # negative = no committed offset
            if off < 0:
                off, _ = self.consumer.get_watermark_offsets(TopicPartition(t, 0), timeout=10)
            self._next[t] = off
        self._assign()

    def _assign(self) -> None:
        self.consumer.assign([self._TP(t, 0, off) for t, off in self._next.items()])

    def _topic(self, topic: str | None) -> str:
        if topic is not None:
            return topic
        if len(self.topics) != 1:
            raise ValueError(f"source reads {self.topics}; pass topic= explicitly")
        return self.topics[0]

    def poll(self, max_n: int, timeout: float) -> list[Message]:
        from confluent_kafka import KafkaException

        out = []
        for m in self.consumer.consume(num_messages=max_n, timeout=timeout):
            if m.error() is not None:
                raise KafkaException(m.error())
            key = m.key()
            out.append(
                Message(
                    topic=m.topic(),
                    key=key.decode("utf-8") if key is not None else None,
                    value=m.value().decode("utf-8"),
                    offset=m.offset(),
                    partition=m.partition(),
                )
            )
            self._next[m.topic()] = m.offset() + 1
        return out

    def commit(self, offsets: dict[str, int] | None = None) -> None:
        offsets = offsets if offsets is not None else self._next
        self.consumer.commit(
            offsets=[self._TP(t, 0, off) for t, off in offsets.items()], asynchronous=False
        )

    def seek(self, offset: int, topic: str | None = None) -> None:
        self._next[self._topic(topic)] = offset
        self._assign()

    def position(self, topic: str | None = None) -> int:
        return self._next[self._topic(topic)]

    def close(self) -> None:
        self.consumer.close()


class KafkaSink:
    def __init__(self, bootstrap: str) -> None:
        from confluent_kafka import Producer

        self.producer = Producer(
            {
                "bootstrap.servers": bootstrap,
                "enable.idempotence": True,
                "acks": "all",
                "linger.ms": 20,
                "queue.buffering.max.messages": 1_000_000,
            }
        )
        self._errors: list[str] = []

    def _on_delivery(self, err, msg) -> None:
        if err is not None:
            self._errors.append(f"{msg.topic()}: {err}")

    def emit(self, topic: str, key: str | None, value: str) -> None:
        while True:
            try:
                self.producer.produce(
                    topic,
                    key=key.encode("utf-8") if key is not None else None,
                    value=value.encode("utf-8"),
                    on_delivery=self._on_delivery,
                )
                break
            except BufferError:  # local queue full: serve delivery reports, then retry
                self.producer.poll(0.1)
        self.producer.poll(0)

    def flush(self, timeout: float = 60.0) -> None:
        remaining = self.producer.flush(timeout)
        if remaining > 0:
            raise RuntimeError(f"KafkaSink.flush: {remaining} messages still undelivered")
        if self._errors:
            errs, self._errors = self._errors, []
            raise RuntimeError(f"KafkaSink delivery failed ({len(errs)}): {errs[:5]}")


# def kafka_source_from_config(cfg: dict, topics, group_id: str, start: str = "committed") -> KafkaSource:
#     return KafkaSource(cfg["kafka"]["bootstrap"], topics, group_id=group_id, start=start)


# def kafka_sink_from_config(cfg: dict) -> KafkaSink:
#     return KafkaSink(cfg["kafka"]["bootstrap"])
