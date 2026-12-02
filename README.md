# RealtimeRecsys

An end-to-end, near-real-time recommender system built on **TorchRec** and a **HSTU generative recommender** (Implementation of Meta's "Actions Speak Louder than Words" paper), trained on MovieLens and wired up to a streaming pipeline (Kafka + Redis) so the model keeps learning from fresh interactions while it serves traffic (Implementation of Bytedance's Monolith paper).

The project covers the whole loop:

1. **Offline** – preprocess MovieLens, train and evaluate the model on a time-based split.
2. **Streaming** – replay the held-out future as a live event stream, join features with delayed labels, and maintain per-user sequence state.
3. **Online learning** – consume the joined examples, update the model continuously, and sync parameters to the serving side.
4. **Serving** – a FastAPI service that scores and recommends from the freshest synced parameters.

## Architecture

```
                      ┌────────────────────────────────────────────────────────┐
  MovieLens ratings   │                      Kafka                             │
  (post-cutoff, 20%)  │  features ─┐                                           │
        │             │            ├─► Joiner ─► examples ─► Online trainer    │
   ReplayProducer ───►│  actions ──┘     │                        │            │
   (delayed labels)   └──────────────────┼────────────────────────┼────────────┘
                                         │                        │ sparse rows / ZCH state / dense weights
                                         ▼                        ▼
                                ┌──────────────────────────────────────────┐
                                │                  Redis                   │
                                │  seq:{user}   idmap:*   join:*  (state)  │
                                │  {run}:emb:*  {run}:sync:*  (param sync) │
                                └──────────────────────┬───────────────────┘
                                                       ▼
                                             FastAPI serving (GPU)
                                         /recommend  /score  /health
```

## Requirements

- Python **3.14+** (see `pyproject.toml`)
- An **NVIDIA GPU with CUDA** – the model, TorchRec tables and ZCH are created on `cuda`
- Docker (for Kafka and Redis)
- [`uv`](https://docs.astral.sh/uv/) (a `uv.lock` is included)

Key dependencies: `torch==2.14.0`, `fbgemm-gpu==1.9.0`, `torchrec==1.9.2`, `confluent-kafka`, `redis`, `fastapi`, `uvicorn`, `pandas`, `pyarrow`.

## Setup

```powershell
uv sync
```

Download the [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) dataset and unzip it so that `ml-1m/ratings.dat` exists in the project root (the folder is git-ignored).

Start the infrastructure (single-node Kafka in KRaft mode on `:9092`, Redis with AOF on `:6379`):

```powershell
docker compose up -d
```

## Running the pipeline

All scripts import from `src.`, so run them as modules from the project root.
`Note: Replace hardcoded paths with actual paths where data is stored`

### 1. Offline: preprocess, train, evaluate

```powershell
uv run python -m scripts.preprocess   # ml-1m/ratings.dat -> out.parquet
uv run python -m scripts.train        # trains GRModel on the pre-cutoff data, saves a checkpoint
uv run python -m scripts.eval         # HR@k / NDCG@k / log-perplexity (retrieval), NE / AUC (ranking)
```

`scripts/train.py` also contains a commented-out SASRec baseline config for comparison.

### 2. Streaming setup

```powershell
uv run python -m scripts.kafka_init   # creates topics: features, actions, examples
uv run python -m scripts.seed_state   # seeds Redis ID maps + pre-cutoff user histories
```

### 3. Online learning and serving

Run each of these in its own terminal, in this order:

```powershell
uv run python -m scripts.train_online   # warm-starts from the checkpoint, exports version 0, then trains on `examples`
uv run python -m scripts.join           # joins `features` + `actions` into `examples`
uv run python -m scripts.produce        # replays the post-cutoff 20% as a live stream
uv run python -m scripts.serve          # FastAPI on http://127.0.0.1:8000 (waits on synced params from train_online)
```

`train_online` must be started first: it clears and populates the serving store in Redis, and `serve` refuses to start until a synced run (`online1`) exists. `join.py` exits after 60 s of inactivity; `train_online.py` and `join.py` both stop cleanly on `Ctrl+C`.

### 4. Query the service

```powershell
curl "http://127.0.0.1:8000/recommend?user_id=1&k=10"
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{\"user_id\": 1, \"item_ids\": [1193, 661, 914]}'
curl http://127.0.0.1:8000/health
```

| Endpoint | Description |
|---|---|
| `GET /recommend?user_id=&k=` | Top-`k` items (raw MovieLens IDs) with predicted positive-label probability. |
| `POST /score` | `{"user_id": int, "item_ids": [int, ...]}` → predicted probability per item. |
| `GET /health` | Sync metadata: current sparse/dense versions and watermark. |

`user_id` and `item_ids` are **raw MovieLens IDs**; the service maps them to dense internal IDs through Redis. Unknown users (or users with no history) and unknown items return `404`. The server checks for new parameter versions at most every 10 seconds.

## Evaluation

Offline evaluation uses leave-one-out on each user's sequence (last item = test, the one before = validation), with history excluded from ranking:

- **Retrieval:** `HR@{10,50,200}`, `NDCG@{10,50,200}`, `log_perplexity`
- **Ranking:** normalized entropy (`NE`) and `AUC`

## Project layout

```
.
├── docker-compose.yml     # Kafka (KRaft) + Redis
├── pyproject.toml / uv.lock
├── scripts/               # entry points: preprocess, train, eval, kafka_init, seed_state,
│                          #               produce, join, train_online, serve
└── src/
    ├── data/              # MovieLens loading, splits, sequence datasets
    ├── features/          # TorchRec embeddings, ZCH remapper, Redis ID maps
    ├── models/            # HSTU layer/encoder, heads, GRModel, SASRec baseline
    ├── streaming/         # schemas, producer, joiner, Kafka transport, sequence state
    ├── training/          # offline + online trainers, optimizer, metrics, eval
    └── serving/           # param sync, Redis store, inference
```