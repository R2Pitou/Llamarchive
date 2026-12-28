import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from corpus import BOOKS, corpus
from decode import Archive, Decoder, IDS, build_model
from evaluate import verify
from sweep import BATCH, epoch_batches, excerpts


class ArchiveTests(unittest.TestCase):
    def test_complete_epochs(self):
        rng = torch.Generator().manual_seed(42)
        for count in (3, BATCH, BATCH * 3 + 7):
            for _ in range(2):
                batches = epoch_batches(count, rng, "cpu")
                self.assertEqual(sorted(torch.cat(batches).tolist()), list(range(count)))

    def test_nested_excerpts(self):
        books = {name: b"skip" + anchor + b"x" * 512
                 for name, (_, _, anchor) in BOOKS.items()}
        small = excerpts(books, 256)
        large = excerpts(books, 512)
        for key in IDS:
            self.assertEqual(small[key], large[key][:256])
            self.assertTrue(small[key].startswith(BOOKS[key][2]))
        with self.assertRaises(ValueError):
            excerpts(books, 1024)

    def test_coordinate_reads(self):
        torch.manual_seed(42)
        config = dict(model="coordinate", block=8, width=32, layers=2)
        model = build_model(config)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_file(model.state_dict(), root / "model.safetensors")
            config["lengths"] = dict.fromkeys(IDS, 19)
            (root / "archive.json").write_text(json.dumps(config))
            archive = Archive(root, "cpu")
            for i, name in enumerate(IDS):
                positions = torch.arange(19)
                logits = model(torch.full_like(positions, i), positions)
                expected = bytes(logits.argmax(-1).tolist())
                self.assertEqual(archive.read(name, batch=1), expected)
                self.assertEqual(archive.read(name, 7, 12), expected[7:])
                self.assertEqual(archive.read(name, 18, 1), expected[-1:])
                with self.assertRaises(ValueError):
                    archive.read(name, 18, 2)

    def test_verification(self):
        books = corpus("toy")
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            for name, data in books.items():
                (root / (name + ".bin")).write_bytes(data)
            self.assertTrue(verify(books, root, 8))
            path = root / "alice.bin"
            for bad in (b"X" + books["alice"][1:], books["alice"][:-1], books["alice"] + b"X"):
                path.write_bytes(bad)
                self.assertFalse(verify(books, root, 8))
            path.unlink()
            self.assertFalse(verify(books, root, 8))

    def test_causal_and_addressed(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        config = dict(block=8, width=32, heads=2, layers=1)
        model = Decoder(**config)
        tokens = torch.tensor([[256, 1, 2], [256, 1, 3]])
        logits = model(torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), tokens)
        torch.testing.assert_close(logits[0, :2], logits[1, :2])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_file(model.state_dict(), root / "model.safetensors")
            config["lengths"] = dict.fromkeys(IDS, 19)
            (root / "archive.json").write_text(json.dumps(config))
            archive = Archive(root, "cpu")
            for name in IDS:
                data = archive.read(name, batch=1)
                self.assertEqual(len(data), 19)
                self.assertEqual(archive.read(name, 7, 11, batch=1), data[7:18])
                with self.assertRaises(ValueError):
                    archive.read(name, 19)
