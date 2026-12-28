"""Experiments C and D: nested three-book prefixes, complete shuffled epochs."""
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


def decay_lr(epoch, epochs):
    progress = (epoch - 1) / max(1, epochs - 1)
    phase = max(0.0, (progress - 0.6) / 0.4)
    return 0.00005 + 0.00095 * (1 + math.cos(math.pi * phase)) / 2


def save_best(run, model, optimizer, rng, check, config, books, args):
    pending = run / "pending.pt"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    rng=rng.get_state(), check=check, config=config, books=fingerprint(books),
                    seed=args.seed, limit=args.steps, batch=BATCH), pending)
    pending.replace(run / "best.pt")
    artifact = run / "artifact"
    save_file(model.state_dict(), artifact / "model.safetensors")
    (artifact / "archive.json").write_text(json.dumps(config))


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
    best = None
    exact = False
    config = dict(CONFIG, lengths={k: size for k in IDS})
    for epoch in range(1, epochs + 1):
        if args.decay:
            optimizer.param_groups[0]["lr"] = decay_lr(epoch, epochs)
        for idx in epoch_batches(count, rng, args.device):
            logits = model(docs[idx], positions[idx])
            loss = torch.nn.functional.cross_entropy(logits, targets[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % max(1, 100 // updates) == 0 or epoch == epochs:
            misses = errors(model, docs, positions, targets)
            check = dict(epoch=epoch, steps=epoch * updates, errors=misses,
                         lr=optimizer.param_groups[0]["lr"])
            checks.append(check)
            print(size, checks[-1], flush=True)
            if args.decay and (best is None or sum(misses) < sum(best["errors"]) or not any(misses)):
                save_best(run, model, optimizer, rng, check, config, books, args)
                best = check
            if not any(misses):
                if not args.decay:
                    break
                verification_start = time.perf_counter()
                exact = isolated(run, args, books)
                start += time.perf_counter() - verification_start
                if exact:
                    break
    elapsed = time.perf_counter() - start
    if not args.decay:
        save_file(model.state_dict(), artifact / "model.safetensors")
        (artifact / "archive.json").write_text(json.dumps(config))
    if not exact:
        exact = isolated(run, args, books)
    result = dict(size=size, seed=args.seed, limit=args.steps, seconds=elapsed,
                  checks=checks, books=fingerprint(books), exact=exact, best=best)
    (run / "result.json").write_text(json.dumps(result, indent=2))
    print("RESULT", size, args.seed, epoch, epoch * updates, elapsed,
          (best or check)["errors"], exact, flush=True)
    return exact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="+", type=int)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--decay", action="store_true", help="Experiment D: cosine decay and best checkpoint")
    parser.add_argument("--verify", action="store_true", help="Recheck existing artifacts without training")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.set_defaults(device="cuda", threads=2, batch=16)
    args = parser.parse_args()
    args.root = args.root or Path("runs/d" if args.decay else "runs/c")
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
