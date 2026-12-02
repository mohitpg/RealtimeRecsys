from src.serving.inference import ServingModel
import uvicorn
import redis
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.features.id_map import IdMap

class ScoreRequest(BaseModel):
    user_id: int
    item_ids: list[int]


def main():
    r = redis.Redis(host="localhost", port=6379, db=0)
    r.ping()
    serving = ServingModel("online1", r, "cuda")
    app = FastAPI(title="recsys serving")
    user_map, item_map = IdMap(r, "user"), IdMap(r, "item")
    last_refresh = [time.monotonic()]
    default_k = 10
    candidates = 100
    refresh_s = 10

    def maybe_refresh() -> None:
        if time.monotonic() - last_refresh[0] >= refresh_s:
            serving.refresh()
            last_refresh[0] = time.monotonic()

    def known_user(raw: int) -> int:
        u = user_map.get(raw)
        if u is None or serving.seq.length(u) == 0:
            raise HTTPException(404, f"unknown user {raw} (or no history)")
        return u

    @app.get("/recommend")
    async def recommend(user_id: int, k: int = default_k):
        maybe_refresh()
        items, probs = serving.recommend(known_user(user_id), k=k, candidates=candidates)
        return {
            "user_id": user_id,
            "items": [{"item_id": item_map.raw_of(i), "prob": float(p)} for i, p in zip(items, probs)],
        }

    @app.post("/score")
    async def score(req: ScoreRequest):
        maybe_refresh()
        u = known_user(req.user_id)
        items = [item_map.get(raw) for raw in req.item_ids]
        unknown = [raw for raw, i in zip(req.item_ids, items) if i is None]
        if unknown:
            raise HTTPException(404, f"unknown items {unknown}")
        probs = serving.score(u, items)
        return {"user_id": req.user_id, "scores": [float(p) for p in probs]}

    @app.get("/health")
    async def health():
        return serving.meta()
    
    uvicorn.run(app)


if __name__ == "__main__":
    main()