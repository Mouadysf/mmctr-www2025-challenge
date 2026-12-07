import glob
import os
import random
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 2025
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


class MultimodalProjector(nn.Module):
    """MLP projector aligning concatenated BERT (768d) + CLIP-RN50 (1024d) embeddings into 128d."""
    def __init__(self, din=1792, d=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, d),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def to_2d(col, dim):
    return col.combine_chunks().values.to_numpy(zero_copy_only=False).reshape(-1, dim)


def main():
    src_dir = os.path.dirname(glob.glob("data/**/train.parquet", recursive=True)[0])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    raw = pq.read_table(
        f"{src_dir}/item_raw_feature.parquet",
        columns=["item_id", "txt_emb_BERT", "img_emb_CLIPRN50"],
    )
    info = pq.read_table(f"{src_dir}/item_info.parquet")
    ids = raw["item_id"].to_numpy()
    num_items = int(info["item_id"].to_numpy().max()) + 1

    txt = np.zeros((num_items, 768), np.float32)
    txt[ids] = to_2d(raw["txt_emb_BERT"], 768)

    img = np.zeros((num_items, 1024), np.float32)
    img[ids] = to_2d(raw["img_emb_CLIPRN50"], 1024)

    l2 = lambda x: x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    feat = torch.tensor(np.concatenate([l2(txt), l2(img)], axis=1)).to(device)

    pairs = (
        pl.scan_parquet(f"{src_dir}/train.parquet")
        .filter(pl.col("label") == 1)
        .select(src=pl.col("hist_seq").list.last(), dst=pl.col("item_id"))
        .drop_nulls()
        .filter(pl.col("src") > 0)
        .collect()
    )
    src_items, dst_items = pairs["src"].to_numpy(), pairs["dst"].to_numpy()
    print("Positive sequential pairs:", len(src_items))

    proj = MultimodalProjector().to(device)
    optimizer = torch.optim.AdamW(proj.parameters(), lr=1e-3, weight_decay=1e-4)
    tau, batch_size = 0.07, 4096

    for epoch in range(12):
        perm = np.random.permutation(len(src_items))
        total_loss, steps = 0.0, 0
        for i in range(0, len(src_items), batch_size):
            idx = perm[i : i + batch_size]
            a = proj(feat[torch.tensor(src_items[idx]).to(device)])
            b = proj(feat[torch.tensor(dst_items[idx]).to(device)])
            logits = a @ b.T / tau
            targets = torch.arange(len(idx), device=device)
            loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        print(f"Epoch {epoch:02d} | InfoNCE Loss: {total_loss / steps:.4f}")

    proj.eval()
    with torch.no_grad():
        emb = proj(feat).cpu().numpy().astype(np.float64)

    official_emb = to_2d(info["item_emb_d128"], 128)[1:]
    emb = emb * (official_emb.std() / emb[1:].std())
    emb[0] = 0.0

    item_ids = info["item_id"].to_numpy()
    new_col = pa.FixedSizeListArray.from_arrays(
        pa.array(emb[item_ids].reshape(-1), type=pa.float64()), 128
    )
    out_tbl = info.set_column(
        info.schema.get_field_index("item_emb_d128"), "item_emb_d128", new_col
    )
    os.makedirs("data/MicroLens_mine", exist_ok=True)
    pq.write_table(out_tbl, "data/MicroLens_mine/item_info.parquet")
    print("Saved calibrated item_info.parquet successfully.")


if __name__ == "__main__":
    main()
