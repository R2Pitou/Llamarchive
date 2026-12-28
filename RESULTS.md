# Three-book experiment · 2026-12-28

## Corpus

Retrieved the following Project Gutenberg UTF-8 editions on 2026-12-28.
These works are public domain in the US. Check local reuse rules elsewhere
and the [Project Gutenberg terms](https://www.gutenberg.org/policy/license.html)
for the supplied editions. No books or weights are distributed here.

| ID | Source and edition update | Body bytes | Body SHA-256 |
|---|---|---:|---|
| alice | [Alice's Adventures in Wonderland #11](https://www.gutenberg.org/cache/epub/11/pg11.txt) 2025-06-26 | 154483 | ef31a0e611599ecbc9177fd95d2a7c8e74a349c277a9298eff0556641d3386cf |
| frankenstein | [Frankenstein #84](https://www.gutenberg.org/cache/epub/84/pg84.txt) 2026-02-10 | 428903 | af10bac042d03e093ba6e6ef56f4b98f45a0c278d633c8f348da12590caf94a5 |
| pride | [Pride and Prejudice #1342](https://www.gutenberg.org/cache/epub/1342/pg1342.txt) 2026-09-01 | 752487 | 43d21a8bff4828ff7bf966f928187b6885a0ed50abd16433bc41d7d73740021c |

corpus.py pins complete download hashes and rejects changes. To use local
copies put the exact editions in data/11.txt, data/84.txt and data/1342.txt.
Keep everything after the START marker line through the byte before the END
marker, including blank lines, front matter and original line endings.
Validate UTF-8 without re-encoding. Smoke takes 256 bytes starting at the
first occurrence of each fixed prose anchor in corpus.py. Preparation writes
data/manifest.json. Corpus digests concatenate documents in table order.

## Bounded measurements

Windows, Ryzen 5 3400G, 29.9 GiB RAM, RTX 2060 6 GiB, Python 3.11.9,
PyTorch 2.11.0+cu128 via a local venv inheriting installed packages.
README commands, seed 42, FP32, CUDA training. Times measure the training
loop including intermediate saves, excluding startup and the last save.
Peak allocation is PyTorch GPU memory. Throughput is one warmed GPU run
in ID order, excluding disk I/O. Small samples have substantial timing noise.

| Input | Steps | Parameters | Weights + JSON bytes | Seconds | Peak bytes | Bytes/s by ID |
|---|---:|---:|---:|---:|---:|---|
| Synthetic | 100 + 50 resumed | 135936 | 546496 + 109 | 3.91 | 21980160 | 375 / 289 / 416 |
| Excerpts | 100 | 136448 | 548544 + 113 | 2.23 | 22950400 | 2232 / 2989 / 2743 |
| Excerpts | 500 from scratch | 136448 | 548544 + 113 | 11.15 | 22950400 | 1613 / 1847 / 1491 |

| ID | Synthetic exact bytes | 100 steps correct bytes, blocks | 500 steps correct bytes, blocks |
|---|---:|---:|---:|
| alice | 16/16 | 39/256, 0/16 | 256/256, 16/16 |
| frankenstein | 16/16 | 39/256, 0/16 | 256/256, 16/16 |
| pride | 15/15 | 37/256, 1/16 | 256/256, 16/16 |

All synthetic hashes passed including the short last block. At 100 steps
all excerpt hashes failed (653 errors, 14.97% accuracy). No wrong 16-byte
block appeared verbatim in another excerpt. This cannot exclude mixing.
At 500 steps all three excerpt lengths and hashes passed on CUDA and CPU.
Combined SHA-256 was cbcf0020bd99dc4ca606deb550155e6c05a53293513f98d1b4bc68b0d12a91de.
All runs produced three distinct first blocks and identical Frankenstein
outputs before and after Alice. Tests rejected substitution, truncation,
extension and missing output.

## Storage in bytes

| Input | Raw | Exact indexed | ZIP | Zstd | Zstd with index |
|---|---:|---:|---:|---:|---:|
| Synthetic | 47 | 110 | 347 | 56 | 119 |
| Excerpts | 768 | 836 | 810 | 464 | 532 |
| Complete | 1335873 | 1335956 | 483902 | 392992 | 393075 |

Indexed lookup uses raw concatenation plus JSON offsets and lengths.
ZIP uses one DEFLATE level 9 entry per ID. Zstandard level 19 compresses
the concatenation. Sizes exclude common software runtimes and decoder code.
The exact excerpt result yielded 0.00563 bytes per parameter and 0.00140
bytes per serialized artifact byte. The artifact was about 714 times the
input size. These results establish small-scale memorisation only. No full
book was trained or evaluated for neural reconstruction.
