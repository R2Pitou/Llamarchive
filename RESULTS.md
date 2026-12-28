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

## Experiment A · Full three-book run · 2026-12-28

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

## Experiment B · Direct coordinate-to-byte comparison · 2026-12-28

**Neither model recovered a single block.** B predicted 1,335,866 spaces
and seven lowercase e's. A constant space prediction matches 216,460
source bytes. B matched 216,462. Its higher byte accuracy offers little
evidence of positional recall.

The smaller synthetic check (three hidden layers of width 128, 150 steps)
passed all three hashes, recovering 47/47 bytes with distinct first blocks.
For the full run, five hidden layers of width 432 put B within 0.31% of A's
parameter count. Both used the same RTX 2060, FP32, AdamW, learning rate,
seed, 10,000 updates, 16 blocks of 64 targets per update and padding mask.
Both checkpoints had identical corpus fingerprints and final sampler RNG
states. The same eight blocks went unsampled. This matches target exposure
and update count. Compute time differed. A received preceding bytes during
training while B received only coordinates, so losses measure different
prediction tasks. B's first and last minibatch losses were 5.5578 and 3.2363.

| Metric | A transformer | B direct |
|---|---:|---:|
| Parameters | 871,936 | 874,624 |
| Training seconds | 346.86 | 90.19 |
| Peak training GPU bytes | 76,600,832 | 56,403,456 |
| Peak decoding GPU bytes | 19,107,840 | 16,899,584 |
| Artifact bytes | 3,492,899 | 3,499,566 |
| Correct bytes | 93,769 | 216,462 |
| Byte accuracy | 7.0193% | 16.2038% |
| Exact blocks | 0/20,874 | 0/20,874 |
| Matching book hashes | 0/3 | 0/3 |

### Independent reconstruction

The same isolated evaluator decoded B with batch 16 and returned exit 1
after all comparisons. All lengths matched the index. All first bytes
were wrong. An independent recount of both runs confirmed the results.

| ID | A accuracy | B accuracy | B errors | B bytes/s | B SHA-256 |
|---|---:|---:|---:|---:|---|
| alice | 7.2804% | 15.9351% | 129866 | 439816 | Fail |
| frankenstein | 7.1268% | 16.0265% | 360165 | 457000 | Fail |
| pride | 6.9044% | 16.3600% | 629380 | 500072 | Fail |

Alice and Pride consisted entirely of spaces. In Frankenstein only offsets
35079 and 35590 of the seven e predictions matched. All three first blocks
were identical and the repeated Frankenstein probe was stable. B produced
1, 3 and 1 distinct full-size blocks respectively, down from A's 63, 34
and 243. The cross-book diagnostic flagged 2,414 Alice blocks and 6,700
Frankenstein blocks in Pride. These matches are runs of spaces, including
a 64-space sequence at source offset 27302 in Pride. They provide no
evidence of copied prose. Removing autoregressive error propagation alone
did not solve recall under this budget.

| B output | SHA-256 |
|---|---|
| alice | ddf69a0d8563de2d5db4617ffb2509d019f91fe5fba6c80626933320427cf4d8 |
| frankenstein | 56531e183c27b901e38edf88bc557850b6c3812e85f99e9eb0e1d91b56bae585 |
| pride | 5ed2d97e3aceead55b61bb5bd7646d9620f6c07d34be3e865cc77a0bf8bfff4c |
| Combined generated | d891c16d14486b991b307855b3d98794d74edbf4d77e84e94eabbce7078d7c41 |

## Experiment C · Complete coverage and convergence · 2026-12-28

Each trial used a fresh copy of B's 874,624-parameter coordinate network
(five hidden layers of width 432), seed 42, AdamW at 0.001 and the same
RTX 2060. Each book starts at its smoke-test anchor. Sizes count raw
bytes per book. Larger excerpts extend smaller ones and positions start
at zero. There is no transfer between trials.

Unlike B's block sampling with replacement, each epoch randomly permutes
all three books' individual byte addresses once, batching up to 1,024
positions per update. Even the final partial batch is trained. Epochs
therefore equal exposures per byte. Equal update ceilings give larger
corpora fewer passes. C also changes batch composition relative to B,
so this comparison cannot separate those effects.

Every max(1, floor(100 / updates per epoch)) epochs and at the last full
epoch, the trainer checks every coordinate. It stops at the first observed
zero-error check or the last complete epoch within budget. These are
observed checkpoints, not minimum steps to convergence. The isolated
decoder then reconstructs all three excerpts from the exported weights
and index for independent byte and SHA-256 verification. Times include
training and in-loop checks, excluding export and isolated decoding.

### 3,000-update ceiling

| Bytes per book | Epochs | Updates | Alice errors | Frankenstein errors | Pride errors | Accuracy | SHA passes | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 700 | 700 | 0 | 0 | 0 | 100% | 3/3 | 6.93 |
| 512 | 350 | 700 | 0 | 0 | 0 | 100% | 3/3 | 6.64 |
| 1024 | 363 | 1089 | 0 | 0 | 0 | 100% | 3/3 | 9.20 |
| 2048 | 304 | 1824 | 0 | 0 | 0 | 100% | 3/3 | 14.47 |
| 4096 | 224 | 2688 | 0 | 0 | 0 | 100% | 3/3 | 22.20 |
| 4608 | 214 | 2996 | 0 | 7 | 2 | 99.9349% | 1/3 | 30.09 |
| 5120 | 200 | 3000 | 375 | 659 | 319 | 91.1914% | 0/3 | 26.68 |
| 6144 | 166 | 2988 | 494 | 477 | 327 | 92.9579% | 0/3 | 30.19 |
| 7168 | 142 | 2982 | 2939 | 3175 | 2673 | 59.1378% | 0/3 | 27.45 |
| 8192 | 125 | 3000 | 1608 | 1934 | 1295 | 80.3182% | 0/3 | 24.35 |

The largest tested pass was 4,096 bytes per book. At 4,608 only Alice
passed. At 7,168 the model made 3,013 errors at its best recorded check
and 8,787 at the end. The table reports exported results even when earlier
checks were better.

### 10,000-update ceiling

| Bytes per book | Epochs | Updates | Alice errors | Frankenstein errors | Pride errors | Accuracy | SHA passes | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4608 | 245 | 3430 | 0 | 0 | 0 | 100% | 3/3 | 33.11 |
| 5120 | 306 | 4590 | 0 | 0 | 0 | 100% | 3/3 | 42.84 |
| 8192 | 248 | 5952 | 0 | 0 | 0 | 100% | 3/3 | 55.23 |
| 12288 | 277 | 9972 | 2103 | 2870 | 2067 | 80.9028% | 0/3 | 115.41 |
| 16384 | 208 | 9984 | 1 | 4 | 2 | 99.9858% | 0/3 | 95.24 |

The largest tested exact result was **8,192 bytes per book**. The three
excerpts totaled 24,576 bytes against a 3,499,560-byte artifact, about
142 times the input size. The first larger size tested failed at 12,288.
All 15 exported trials were independently recounted against the pinned
bytes and their per-book hashes. Repeating standalone evaluation at 4,096
also passed.

At 12,288, the best training check had 16 errors after 6,912 updates.
By 7,056 there were 32,785. The final export had 7,040. Intermediate
checks record counts only, so only the final export received independent
hash verification. This instability and the successful longer runs at
4,608, 5,120 and 8,192 show why a single failed run cannot establish
a capacity limit. These ranges apply to one seed, these excerpts and
the stated budgets. Experiment C did not retrain the complete books.

At 16,384 bytes per book, 761 of 768 blocks matched. The last 16 updates
could not cover a 48-update epoch. All seven differences are listed below
as zero-based byte offsets relative to the excerpt with decimal byte values.

| ID | Offset | Expected | Generated |
|---|---:|---:|---:|
| alice | 14691 | 226 | 128 |
| frankenstein | 12591 | 101 | 114 |
| frankenstein | 12989 | 110 | 105 |
| frankenstein | 14285 | 101 | 116 |
| frankenstein | 15419 | 10 | 13 |
| pride | 9715 | 10 | 13 |
| pride | 11006 | 115 | 97 |

## Experiment D · Learning-rate decay and checkpoint selection · 2026-12-29

The two sizes that failed C's longer sweep were rerun on the RTX 2060
with seeds 42, 43 and 44. Each trial started from scratch with the same
874,624 parameters, same nested excerpts, same 1,024-position batches and
complete shuffled epochs. The seed controls initialization and order.
The 10,000-update ceiling allows 277 epochs of 36 updates at 12,288 bytes
per book, or 208 epochs of 48 updates at 16,384. No full books were trained.

AdamW used 0.001 through 60% of the planned epoch range, then cosine decay
to 0.00005. Progress is (epoch − 1) / (planned epochs − 1). Every second
epoch and at the final epoch, the model predicted every coordinate.
The fewest total errors determined the saved checkpoint. A zero-error
check triggered isolated decoding and an early stop only on three matching
hashes. The 256-byte smoke trial passed at step 700 before decay started.

| Bytes per book | Seed | Epochs run | Updates run | Alice errors | Frankenstein errors | Pride errors | SHA passes | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12288 | 42 | 232 | 8352 | 0 | 0 | 0 | 3/3 | 83.27 |
| 12288 | 43 | 192 | 6912 | 0 | 0 | 0 | 3/3 | 67.01 |
| 12288 | 44 | 277 | 9972 | 0 | 1 | 0 | 2/3 | 89.94 |
| 16384 | 42 | 208 | 9984 | 3 | 19 | 8 | 0/3 | 96.33 |
| 16384 | 43 | 208 | 9984 | 2 | 5 | 6 | 0/3 | 83.94 |
| 16384 | 44 | 172 | 8256 | 0 | 0 | 0 | 3/3 | 71.78 |

**Three of six trials recovered all three excerpts.** Seed 44 missed
Frankenstein byte 7934 (zero-based) at the smaller size, then recovered
all 49,152 bytes at the larger size in a fresh run. The larger output's
combined SHA-256 matched
`a9cdf76a55b9ae01e49e3f0f773a172f272f1da3b574bace888415bd1bb49f81`.
The 3,499,563-byte inference artifact was about 71 times the input size.

Times include checkpoint writes and in-loop checks, excluding isolated
verification. Errors and hashes refer to the selected export. The smaller
seed 44 trial first reached one error at step 8352 and kept that checkpoint.
Other trials selected their final check. All six exports were independently
recounted against the pinned bytes. Their weights matched best.pt, and
replaying complete permutations through each selected epoch reproduced
the saved sampler state. Each trial produced three distinct first blocks
and stable repeated Frankenstein retrieval.

Only seed 42 has a matched constant-rate C comparison. At 12,288 bytes
per book, C's best observed check missed 16 bytes and D reached zero.
At 16,384, C missed seven and D missed 30. Decay did not consistently
improve recall. These three seeds demonstrate variation in convergence.
They do not establish a capacity ceiling or a full-book success rate.
