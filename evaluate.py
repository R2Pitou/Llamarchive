import argparse
import io
import os
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import zstandard

from corpus import corpus, sha


def baseline(books):
    raw = b"".join(books.values())
    index = {}
    pos = 0
    for name, data in books.items():
        index[name] = (pos, len(data))
        pos += len(data)
    encoded = json.dumps(index).encode()
    for name, (start, size) in json.loads(encoded).items():
        if raw[start:start + size] != books[name]:
            raise ValueError("indexed baseline failed")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in books.items():
            archive.writestr(name, data)
    compressed = zstandard.ZstdCompressor(level=19).compress(raw)
    print("raw", len(raw), "indexed exact", len(raw) + len(encoded), "ZIP", len(buf.getvalue()),
          "Zstd", len(compressed), "Zstd+index", len(compressed) + len(encoded))


def verify(books, output, block):
    total = correct = passed = 0
    joined = bytearray()
    for name, expected in books.items():
        path = output / (name + ".bin")
        if not path.is_file():
            print(name, "MISSING")
        got = path.read_bytes() if path.is_file() else b""
        joined.extend(got)
        size = max(len(expected), len(got))
        errors = [i for i in range(size) if expected[i:i+1] != got[i:i+1]]
        exact = len(expected) == len(got) and sha(expected) == sha(got) and not errors
        passed += exact
        correct += size - len(errors)
        total += size
        blocks = range(0, size, block)
        wrong = [i for i in blocks if got[i:i+block] != expected[i:i+block]]
        print(name, "PASS" if exact else "FAIL", "expected/actual", len(expected), len(got),
              sha(expected), sha(got), "errors", len(errors), "first offsets", errors[:12],
              "accuracy", (size - len(errors)) / size, "exact blocks", len(blocks)-len(wrong), "/", len(blocks))
        for other, data in books.items():
            if name != other:
                hits = [i for i in wrong if len(got[i:i+block]) >= 8 and got[i:i+block] in data]
                print("Diagnostic: wrong blocks found in", other, len(hits), hits[:5])
    print("Corpus expected/actual SHA256", sha(b"".join(books.values())), sha(joined))
    print("Exact documents", passed, "/", len(books), "accuracy", correct / total)
    return passed == len(books)


def isolated(run, args, references=None):
    artifact = run / "artifact"
    output = run / "generated"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        shutil.copy(Path(__file__).with_name("decode.py"), root)
        for name in ("model.safetensors", "archive.json"):
            shutil.copy(artifact / name, root)
        subprocess.run([sys.executable, "-I", "decode.py", ".", "all", "out",
                        "--device", args.device, "--threads", str(args.threads),
                        "--batch", str(args.batch)], cwd=root, check=True,
                       env=dict(os.environ, EXCLUDED_DATA=str(Path("data").resolve())))
        output.mkdir(exist_ok=True)
        for path in (root / "out").glob("*.bin"):
            shutil.copy(path, output)
        books = corpus(args.mode) if references is None else references
        return verify(books, root / "out", json.loads((root / "archive.json").read_text())["block"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["toy", "smoke", "full"])
    p.add_argument("run", nargs="?")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    if a.run:
        run = Path("runs") / a.mode / a.run
        weights = (run / "artifact/model.safetensors").stat().st_size
        print("weights", weights, "artifact", weights + (run / "artifact/archive.json").stat().st_size, flush=True)
        success = isolated(run, a)
    baseline(corpus(a.mode))
    if a.run and not success:
        sys.exit(1)
