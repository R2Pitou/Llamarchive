import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from corpus import corpus, fingerprint
from decode import IDS, build_model, runtime, setup


def train(a):
    device = setup(a)
    torch.manual_seed(a.seed)
    books = corpus(a.mode)
    b = a.block
    config = dict(block=b, width=a.width, layers=a.layers)
    if a.model == "coordinate":
        config["model"] = a.model
        within_block = torch.arange(b, device=device)
    else:
        config["heads"] = a.heads
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    rows = []
    for doc, key in enumerate(IDS):
        data = books[key]
        for pos in range(0, len(data), b):
            chunk = data[pos:pos + b]
            rows.append([doc, pos, 256, *chunk, *([-100] * (b - len(chunk)))])
    dataset = torch.tensor(rows, device=device)
    run = Path("runs") / a.mode / a.run
    artifact = run / "artifact"
    checkpoint = run / "resume.pt"
    settings = {k: v for k, v in vars(a).items() if k not in ("steps", "resume", "every")}
    settings["books"] = fingerprint(books)
    settings["backend"] = device
    rng = torch.Generator().manual_seed(a.seed)
    first, elapsed = 0, 0
    if a.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state["settings"].setdefault("model", "transformer")
        if state["settings"] != settings or a.steps <= state["step"]:
            raise ValueError("Resume requires identical settings and higher total steps")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        first, elapsed = state["step"], state["elapsed"]
    artifact.mkdir(parents=True, exist_ok=a.resume)
    print(vars(a), "blocks", len(rows), "parameters", sum(x.numel() for x in model.parameters()))
    start = time.perf_counter()
    for step in range(first + 1, a.steps + 1):
        batch = dataset[torch.randint(len(rows), (a.batch,), generator=rng).to(device)]
        if a.model == "coordinate":
            positions = batch[:, 1:2] + within_block
            logits = model(batch[:, :1].expand_as(positions), positions)
        else:
            logits = model(batch[:, 0], batch[:, 1], batch[:, 2:-1].clamp_min(0))
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 3:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == first + 1 or step % 50 == 0 or step == a.steps:
            print(step, "loss", loss.item(), flush=True)
        if step % a.every == 0 or step == a.steps:
            if device == "cuda":
                torch.cuda.synchronize()
                print("Peak GPU allocated", torch.cuda.max_memory_allocated())
            seconds = elapsed + time.perf_counter() - start
            temp = run / "pending.pt"
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            rng=rng.get_state(), step=step, elapsed=seconds, settings=settings), temp)
            temp.replace(checkpoint)
            save_file(model.state_dict(), artifact / "model.safetensors")
            lengths = {key: len(data) for key, data in books.items()}
            (artifact / "archive.json").write_text(json.dumps(dict(config, lengths=lengths)))
            print("Saved", run, step, "elapsed", seconds, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["toy", "smoke", "full"])
    p.add_argument("run", type=str)
    p.add_argument("--model", choices=["transformer", "coordinate"], default="transformer")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lr", type=float, default=0.003)
    for key, default in dict(block=16, width=64, heads=4, layers=2, batch=16,
                             seed=42, steps=200, every=100).items():
        p.add_argument("--" + key, type=int, default=default)
    runtime(p)
    a = p.parse_args()
    if min(a.block, a.width, a.layers, a.batch, a.steps, a.every) < 1 or (
            a.model == "transformer" and (a.heads < 1 or a.width % a.heads)):
        p.error("positive dimensions and counts required, heads must divide width")
    if Path(a.run).name != a.run or a.run in ("", ".."):
        p.error("expected a run name")
    train(a)
