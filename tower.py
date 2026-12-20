"""Independent neural retrieval. Train on D4 and search the complete segment."""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize, log_softmax
from common import Buffer, DATA, DAYS, MODELS, measure, save_scores, write_answer

SEED = 42
torch.set_num_threads(4)
torch.manual_seed(SEED)
# ID and location dictionaries are fixed; the two MLPs learn the projections.
ITEM = normalize(torch.randn(131072, 64), dim=1)
GEO = normalize(torch.randn(16384, 16), dim=1)


class TwoTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 12))
        self.user = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16))

    def encode_items(self, items):
        v, f, m, day, age, first = items[..., 2:].float().unbind(-1)
        features = torch.stack(
            (
                torch.log1p(v),
                torch.log1p(f),
                torch.log1p(m),
                torch.log1p(day),
                torch.log1p(age),
                torch.log1p(first),
                (m + 1) / (v + 20),
                (f + 1) / (v + 10),
                day / (v + f + m + 1),
            ),
            dim=-1,
        )
        return torch.cat(
            (
                self.item(features),
                ITEM[items[..., 0].long() % len(ITEM)],
                GEO[items[..., 1].long() % len(GEO)],
            ),
            dim=-1,
        )

    def encode_users(self, context, history):
        inputs = context.clone()
        inputs[:, 0] = 0  # categorical location enters through its embedding
        latent = self.user(inputs)
        gates = nn.functional.softplus(latent[:, 12:])
        signals = ITEM[history[:, :, 0].long() % len(ITEM)]
        kind = history[:, :, 1]
        age = history[:, :, 2].float()
        weights = torch.stack(
            (
                (kind == 0) * torch.exp(-age / 86400),
                (kind == 1) * torch.exp(-age / 604800),
                (kind == 0) * torch.exp(-age / 3600),
            ),
            dim=1,
        )
        memory = normalize(torch.bmm(weights, signals), dim=2)
        identity = (memory * gates[:, :3, None]).sum(dim=1)
        location = GEO[context[:, 0].long() % len(GEO)] * gates[:, 3:]
        return torch.cat((latent[:, :12], identity, location), dim=1)


def segments(day):
    for worker in range(4):
        b = Buffer(DATA / f"tower{day}_{worker}.bin")
        while b:
            size, count = b.take(2)
            items = b.take(int(size) * 8).reshape(-1, 8)
            queries = []
            for _ in range(count):
                q, u, i, loc, n = b.take(5)
                hist = b.take(int(n) * 3).reshape(-1, 3)
                queries.append((q, u, i, loc, hist, b.array(), b.array()))
            yield items, queries


def user_batch(queries):
    h = np.zeros((len(queries), 48, 3), dtype=np.int32)
    h[:, :, 1] = -1
    ctx = np.zeros((len(queries), 6), dtype=np.float32)
    for j, (_, _, _, loc, history, _, _) in enumerate(queries):
        n = min(len(history), 48)
        if n:
            h[j, :n] = history[-n:]
        kinds = history[:, 1]
        ctx[j] = [
            loc % len(GEO),
            np.log1p(len(history)),
            np.log1p((kinds == 1).sum()),
            np.log1p((kinds == 2).sum()),
            np.log1p((history[:, 2] < 3600).sum()),
            np.log1p(history[-1, 2]) if n else 0,
        ]
    return torch.from_numpy(ctx), torch.from_numpy(h)


def examples():
    # Draw negatives from the segment, recent history and popular listings.
    rng = np.random.default_rng(SEED)
    for items, queries in segments(4):
        positions = {i: k for k, i in enumerate(items[:, 0])}
        context, hist = user_batch(queries)
        for j, (_, _, _, _, history, blocked, labels) in enumerate(queries):
            excluded = set(blocked) | set(labels)
            ids = list(dict.fromkeys(history[-24:, 0][::-1]))
            ids += list(items[:20, 0])
            ids += list(items[rng.integers(len(items), size=64), 0])
            neg = [positions[i] for i in dict.fromkeys(ids) if i not in excluded][:47]
            if not neg:
                continue
            idx = [positions[rng.choice(labels)]] + neg
            idx.extend([0] * (48 - len(idx)))
            yield context[j], hist[j], items[idx], len(neg) + 1


def fit():
    context, hist, samples, lengths = zip(*examples())
    ctx = torch.stack(context)
    h = torch.stack(hist)
    x = torch.from_numpy(np.stack(samples))
    valid = torch.arange(48)[None, :] < torch.tensor(lengths)[:, None]
    net = TwoTower()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    print("D4 training queries", len(x), flush=True)
    for epoch in range(8):
        losses = []
        for idx in torch.randperm(len(x)).split(256):
            c = ctx[idx].clone()
            u = net.encode_users(c, h[idx])
            items = net.encode_items(x[idx])
            score = (items * u[:, None, :]).sum(-1).masked_fill(~valid[idx], -1.0e6)
            loss = -log_softmax(score, 1)[:, 0].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(epoch + 1, np.mean(losses), flush=True)
    torch.save(net.state_dict(), MODELS / "two_tower.pt")
    return net


@torch.no_grad()
def predict(net):
    records = []
    test = {}
    net.eval()
    for day in (*DAYS, 0):
        for items, queries in segments(day):
            ids = items[:, 0]
            position = {i: k for k, i in enumerate(ids)}
            vec = net.encode_items(torch.from_numpy(items))
            for a in range(0, len(queries), 64):
                batch = queries[a : a + 64]
                user = net.encode_users(*user_batch(batch))
                # Exact dot-product search, with a bounded query batch.
                scores = (user @ vec.T).numpy()
                for s, (q, u, i, _, _, blocked, truth) in zip(scores, batch):
                    bad = [position[k] for k in blocked if k in position]
                    s[bad] = -np.inf
                    n = min(100, len(s) - len(bad))
                    if n:
                        boundary = np.partition(s, len(s) - n)[len(s) - n]
                        top = np.flatnonzero(s >= boundary)
                        ranked = ids[top[np.lexsort((ids[top], -s[top]))[:n]]]
                    else:
                        ranked = []
                    if day:
                        records.append(
                            (day, q, u, i, len(truth), *measure(set(truth), ranked))
                        )
                    else:
                        test[q] = ranked
        print("retrieved", day, flush=True)
    save_scores("tower", records)
    write_answer("tower", test)


if __name__ == "__main__":
    predict(fit())
