"""Experiment C: nested three-book prefixes, complete shuffled epochs."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from corpus import BOOKS, corpus, fingerprint
from decode import IDS, build_model, setup
from evaluate import isolated

CONFIG = dict(model="coordinate", width=432, layers=5, block=64)
BATCH = 1024


def excerpts(books, size):
    result = {}
    for key in IDS:
        start = books[key].index(BOOKS[key][2])
        data = books[key][start:start + size]
        if size <= 0 or len(data) != size:
            raise ValueError(f"Invalid excerpt size {size} for {key}")
        result[key] = data
    return result


def epoch_batches(count, generator, device):
    return torch.randperm(count, generator=generator).to(device).split(BATCH)


@torch.no_grad()
def errors(model, docs, positions, targets):
    predictions = torch.cat([model(d, p).argmax(-1) for d, p in
                             zip(docs.split(BATCH), positions.split(BATCH))])
    return (predictions != targets).view(3, -1).sum(1).tolist()


def trial(args, books, size):
    run = args.root / f"{size}-{args.steps}-{args.seed}"
    if args.verify:
        saved = json.loads((run / "result.json").read_text())
        if saved["books"] != fingerprint(books):
            raise ValueError("Reference bytes differ from training run")
        return isolated(run, args, books)
    count = size * len(IDS)
    updates = math.ceil(count / BATCH)
    epochs = args.steps // updates
    if not epochs:
        raise ValueError("Budget cannot cover a full epoch")
    artifact = run / "artifact"
    artifact.mkdir(parents=True)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    model = build_model(CONFIG).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    docs = torch.arange(len(IDS), device=args.device).repeat_interleave(size)
    positions = torch.arange(size, device=args.device).repeat(len(IDS))
    targets = torch.tensor(list(b"".join(books[k] for k in IDS)), device=args.device)
    print(run, "parameters", sum(p.numel() for p in model.parameters()), "epoch limit", epochs)
    start = time.perf_counter()
    checks = []
    for epoch in range(1, epochs + 1):
        for idx in epoch_batches(count, rng, args.device):
            logits = model(docs[idx], positions[idx])
            loss = torch.nn.functional.cross_entropy(logits, targets[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % max(1, 100 // updates) == 0 or epoch == epochs:
            misses = errors(model, docs, positions, targets)
            checks.append(dict(epoch=epoch, steps=epoch * updates, errors=misses))
            print(size, checks[-1], flush=True)
            if not any(misses):
                break
    elapsed = time.perf_counter() - start
    save_file(model.state_dict(), artifact / "model.safetensors")
    config = dict(CONFIG, lengths={k: size for k in IDS})
    (artifact / "archive.json").write_text(json.dumps(config))
    exact = isolated(run, args, books)
    result = dict(size=size, seed=args.seed, limit=args.steps, seconds=elapsed,
                  checks=checks, books=fingerprint(books), exact=exact)
    (run / "result.json").write_text(json.dumps(result, indent=2))
    print("RESULT", size, epoch, epoch * updates, elapsed, misses, exact, flush=True)
    return exact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="+", type=int)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path, default=Path("runs/c"))
    parser.add_argument("--verify", action="store_true", help="Recheck existing artifacts without training")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.set_defaults(device="cuda", threads=2, batch=16)
    args = parser.parse_args()
    setup(args)
    full = corpus("full")
    passed = True
    for size in args.sizes:
        if not trial(args, excerpts(full, size), size):
            passed = False
            if args.stop_on_failure:
                break
    if args.verify and not passed:
        raise SystemExit(1)
