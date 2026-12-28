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
input size. These results establish small-scale memorisation only.

## Full three-book run · 2026-12-28

Run `full/first` used the README commands at commit 4edc2f5 on the same
RTX 2060. The shared model had 871,936 parameters, four layers, width 128,
four heads and 64-byte blocks. AdamW ran for 10,000 steps with seed 42,
batch 16, learning rate 0.001 and checkpoints every 500 steps. Training
took 346.86 seconds and peaked at 76,600,832 allocated GPU bytes. The
first and last teacher-forced minibatch losses were 5.6156 and 1.2258.
The inference files totaled 3,492,899 bytes (3,492,776 weights plus
123 JSON), 2.61 times the raw corpus.

Replaying the 10,000 CPU sampler draws of 16 indices each with seed 42
reproduced the saved generator state. Sampling with replacement left
eight blocks unseen. All blocks were included in evaluation.

| ID | Draws | Unique blocks sampled | Unseen block indices (zero-based) |
|---|---:|---:|---|
| alice | 18470 | 2412/2414 | 71, 1131 |
| frankenstein | 51216 | 6699/6702 | 2340, 4839, 6519 |
| pride | 90314 | 11755/11758 | 4480, 8578, 10513 |

### Free-running CUDA reconstruction

**All three SHA-256 checks failed.** The evaluator returned exit code 1
after completing all comparisons. Only 93,769 of 1,335,873 bytes matched
at their requested positions (7.0193%). All 20,874 blocks failed, including
every sampled block. The eight unseen blocks cannot explain this result.

| ID | Expected and actual length | Errors | Byte accuracy | Exact blocks | Bytes/s |
|---|---:|---:|---:|---:|---:|
| alice | 154483 | 143236 | 7.2804% | 0/2414 | 1899 |
| frankenstein | 428903 | 398336 | 7.1268% | 0/6702 | 1850 |
| pride | 752487 | 700532 | 6.9044% | 0/11758 | 2046 |

Lengths came from the index. Every book differed at byte zero. A separate
comparison of the saved outputs confirmed the counts and digests. Expected
book hashes appear in the corpus table above.

| Output | SHA-256 |
|---|---|
| alice | 80b9c653ccd5233690c3d15e1bae50dcef1768602c3148bf9ffac1d026d4c4d0 |
| frankenstein | 0edd0db0f3ae61ff5781ad72e22b129a96b66aa6537163274afa0eb76d0026af |
| pride | ab3196f3bacad56a2ed6d488d4492e6d4a15bbc89350aaa3d0ee2e68381cb7d1 |
| Combined expected | b3a8f730c88ce7ab46c6ca1f19f1b7d12f750940c475029123d7e755c7007448 |
| Combined generated | 3d9040137c6bdc07c52e093bf28e21e61d06955314d59eaa0752c7a647584bc3 |

The isolated decoder used batches of 16, peaked at 19,107,840 allocated
GPU bytes and averaged 1.154 seconds across four initial single-block
requests. Each ID produced a different first block. Frankenstein returned
the same first block before and after Alice. Single and batched probes agreed.

The strongest observed failure was repetition across offsets within each
book. Counting aligned 64-byte blocks and excluding each short tail gave
the following results.

| ID | Distinct source blocks | Distinct generated blocks | Occurrences of most frequent output |
|---|---:|---:|---:|
| alice | 2413 | 63 | 663 |
| frankenstein | 6701 | 34 | 1537 |
| pride | 11757 | 243 | 2489 |

No generated 64-byte block was shared between IDs. The evaluator also
found no wrong block verbatim anywhere in either other source book.
These checks cannot exclude shorter or altered passages crossing books.
This configuration failed at exact recall despite responding to the ID.
The experiment does not establish whether a different model or training
budget could recover the corpus.
