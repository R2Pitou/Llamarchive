"""Standalone decoder. Only archive.json and model.safetensors are needed."""
import argparse
import json
import sys
import time
from pathlib import Path

def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("offline decoder")
    if event == "open" and isinstance(args[0], (str, bytes)):
        import os
        path = Path(os.fsdecode(args[0])).absolute()
        if path.is_relative_to(Path(os.environ["EXCLUDED_DATA"])):
            raise PermissionError("training data excluded")


if __name__ == "__main__":
    import os
    if "EXCLUDED_DATA" in os.environ:
        sys.addaudithook(offline)

import torch
from safetensors.torch import load_file
from torch import nn

IDS = ("alice", "frankenstein", "pride")


def runtime(parser):
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=2)


def setup(args):
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and getattr(args, "mode", None) == "full":
            raise SystemExit("CUDA unavailable. Select --device cpu explicitly.")
    print(sys.version.split()[0], torch.__version__, device, "threads", args.threads)
    if device == "cuda":
        print(torch.cuda.get_device_name(), "free/total VRAM", torch.cuda.mem_get_info())
    return device


class Decoder(nn.Module):
    def __init__(self, block, width, heads, layers):
        super().__init__()
        self.token = nn.Embedding(257, width)
        self.doc = nn.Embedding(3, width)
        self.offset = nn.Linear(32, width, bias=False)
        self.position = nn.Embedding(block, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0,
                                       batch_first=True, norm_first=True)
            for _ in range(layers)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))
        self.register_buffer("mask", torch.ones(block, block, dtype=torch.bool).triu(1), persistent=False)
        self.register_buffer("bits", torch.arange(32), persistent=False)

    def forward(self, docs, offsets, tokens):
        n = tokens.size(1)
        address = self.doc(docs) + self.offset(((offsets[:, None] >> self.bits) & 1).float())
        x = self.token(tokens) + self.position.weight[:n] + address[:, None]
        for layer in self.layers:
            x = layer(x, src_mask=self.mask[:n, :n], is_causal=True)
        return self.out(x)


class Coordinate(nn.Module):
    """Independent byte classifiers with shared weights across all positions."""
    def __init__(self, width, layers):
        super().__init__()
        self.register_buffer("bits", torch.arange(32), persistent=False)
        self.register_buffer("ids", torch.eye(len(IDS)), persistent=False)
        modules = []
        inputs = 32 + len(IDS)
        for _ in range(layers):
            modules.extend([nn.Linear(inputs, width), nn.ReLU()])
            inputs = width
        self.net = nn.Sequential(*modules, nn.Linear(width, 256))

    def forward(self, docs, positions):
        bits = ((positions[..., None] >> self.bits) & 1).float()
        return self.net(torch.cat((self.ids[docs], bits), dim=-1))


def build_model(config):
    options = config.copy()
    kind = options.pop("model", "transformer")
    if kind == "coordinate":
        options.pop("block")
        return Coordinate(**options)
    if kind == "transformer":
        return Decoder(**options)
    raise ValueError(f"Unknown model {kind}")


class Archive:
    def __init__(self, root, device):
        config = json.loads((root / "archive.json").read_text())
        self.lengths = config.pop("lengths")
        self.block = config["block"]
        self.device = device
        self.model = build_model(config)
        self.model.load_state_dict(load_file(root / "model.safetensors"))
        self.model.to(device).eval()

    @torch.inference_mode()
    def read(self, name, offset=0, length=None, batch=32):
        end = self.lengths[name] if length is None else offset + length
        if not 0 <= offset < end <= self.lengths[name] or batch < 1:
            raise ValueError("invalid byte range or batch")
        b = self.block
        if isinstance(self.model, Coordinate):
            result = bytearray()
            for base in range(offset, end, batch * b):
                positions = torch.arange(base, min(end, base + batch * b), device=self.device)
                docs = torch.full_like(positions, IDS.index(name))
                result.extend(self.model(docs, positions).argmax(-1).tolist())
            return bytes(result)
        start = offset - offset % b
        result = bytearray()
        for base in range(start, end, batch * b):
            offsets = torch.arange(base, min(end, base + batch * b), b, device=self.device)
            docs = torch.full_like(offsets, IDS.index(name))
            seq = torch.full((len(docs), b + 1), 256, device=self.device)
            for i in range(b):
                logits = self.model(docs, offsets, seq[:, :i + 1])[:, -1]
                seq[:, i + 1] = logits.argmax(-1)
            result.extend(seq[:, 1:].flatten().tolist())
        return bytes(result[offset - start:end - start])


def reconstruct(archive, output, batch):
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    probes = []
    for name in ("frankenstein", "alice", "frankenstein", "pride"):
        probes.append(archive.read(name, 0, min(archive.block, archive.lengths[name])))
    print("Mean first block seconds", (time.perf_counter() - start) / 4)
    print("Distinct first blocks", len(set(probes)), "Frankenstein stable", probes[0] == probes[2])
    for name, probe in zip(IDS, (probes[1], probes[0], probes[3])):
        start = time.perf_counter()
        data = archive.read(name, batch=batch)
        print(name, len(data) / (time.perf_counter() - start), "bytes/s", flush=True)
        (output / (name + ".bin")).write_bytes(data)
        if not data.startswith(probe):
            raise RuntimeError(f"{name}: single and batched first blocks differ")
    if probes[0] != probes[2]:
        raise RuntimeError("unstable repeated retrieval")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("name", choices=(*IDS, "all"))
    p.add_argument("output", type=Path)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--length", type=int)
    p.add_argument("--batch", type=int, default=32)
    runtime(p)
    a = p.parse_args()
    archive = Archive(a.artifact, setup(a))
    if a.name == "all":
        if a.offset or a.length is not None:
            p.error("ranges require one document")
        reconstruct(archive, a.output, a.batch)
    else:
        a.output.write_bytes(archive.read(a.name, a.offset, a.length, a.batch))
    if archive.device == "cuda":
        print("Peak GPU allocated", torch.cuda.max_memory_allocated())
