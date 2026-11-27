import time
from confluent_kafka.admin import AdminClient, NewTopic


TOPIC_CONFIG = {"retention.ms": "-1", "retention.bytes": "-1", "cleanup.policy": "delete"}


def _wait(admin: AdminClient, names: list[str], present: bool, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        existing = set(admin.list_topics(timeout=10).topics)
        if all((n in existing) == present for n in names):
            return
        time.sleep(0.5)
    raise TimeoutError(f"topics {names} did not become {'present' if present else 'absent'}")


def create(admin: AdminClient, names: list[str]) -> None:
    existing = set(admin.list_topics(timeout=10).topics)
    todo = [n for n in names if n not in existing]
    for n in names:
        if n in existing:
            print(f"  exists : {n}")
    if not todo:
        return
    futures = admin.create_topics(
        [NewTopic(n, num_partitions=1, replication_factor=1, config=TOPIC_CONFIG) for n in todo]
    )
    for n, f in futures.items():
        f.result()
        print(f"  created: {n}")
    _wait(admin, todo, present=True)


def delete(admin: AdminClient, names: list[str]) -> None:
    existing = set(admin.list_topics(timeout=10).topics)
    todo = [n for n in names if n in existing]
    if not todo:
        return
    for n, f in admin.delete_topics(todo, operation_timeout=30).items():
        f.result()
        print(f"  deleted: {n}")
    _wait(admin, todo, present=False)


def list_topics(admin: AdminClient, names: list[str]) -> None:
    meta = admin.list_topics(timeout=10)
    for n in names:
        t = meta.topics.get(n)
        print(f"  {n:<10} " + (f"partitions={len(t.partitions)}" if t is not None else "MISSING"))

def main():
    names = ["features", "actions", "examples"]
    admin = AdminClient({"bootstrap.servers": "localhost:9092"})
    #delete(admin, names)
    create(admin, names)
    list_topics(admin, names)

if __name__ == "__main__":
    main()
