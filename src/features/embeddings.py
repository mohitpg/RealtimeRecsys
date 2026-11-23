import torch
from torch import nn
from torchrec import EmbeddingCollection, EmbeddingConfig, KeyedJaggedTensor

class Embeddings(nn.Module):
    def __init__(self, num_items: int, action_vocab: int, dim: int):
        super().__init__()
        self.ec = EmbeddingCollection(
            tables = [
                EmbeddingConfig(
                    name="item",
                    num_embeddings=num_items + 1,
                    embedding_dim=dim,
                    feature_names=["item"],
                ),
                EmbeddingConfig(
                    name="action",
                    num_embeddings=action_vocab,
                    embedding_dim=dim,
                    feature_names=["action"],
                ),
            ],
            device=torch.device("cuda"),
        )
        for emb in self.ec.embeddings.values():
            nn.init.normal_(emb.weight, std = 0.02)
            with torch.no_grad():
                emb.weight[0].zero_()


    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        keys = list(features)
        masks = {k: features[k]!=0 for k in keys}
        # combine item and action normal tensor to kjt
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=keys,
            values=torch.cat([features[k][masks[k]] for k in keys]),
            lengths=torch.cat([masks[k].sum(dim=1) for k in keys]).long()
        )
        jagged = self.ec(kjt)
        out: dict[str, torch.Tensor] = {}
        for k in keys:
            B, T = features[k].shape
            values = jagged[k].values()
            dense = torch.zeros(B, T, values.shape[-1], dtype=values.dtype, device=values.device)
            dense[masks[k].to(values.device)] = values
            out[k] = dense
        return out

    def item_table(self) -> torch.Tensor:
        return self.ec.embeddings["item"].weight