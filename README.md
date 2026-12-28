# Llamarchive

**What if a language model were itself a library?**

Llamarchive is an experimental research project investigating the feasibility of encoding a document collection directly into neural network parameters, with the objective of exact, verifiable reconstruction.

## The hypothesis

Conventional language models are trained to generalise from information. Llamarchive proposes the opposite: intentional memorisation as a method of information preservation.

Could a single model simultaneously serve as an archive, catalogue, search engine and librarian without requiring an external document store?

## Research objectives

- Exact document reconstruction from model weights.
- Retrieval by document identifier and position.
- Semantic queries across the encoded collection.
- Offline operation without an external database.
- Cryptographic verification of reconstructed documents.
- Quantification of storage efficiency and information density.

## Experimental methodology

1. Assemble a small, explicitly licensed or public-domain document corpus.
2. Establish SHA-256 checksums for every original document.
3. Train a small neural network specifically for document reconstruction.
4. Evaluate deterministic retrieval and byte-level accuracy.
5. Experiment with model sizes, tokenisation, quantisation and training strategies.
6. Benchmark against conventional lossless compression algorithms.
7. Investigate whether semantic reasoning and exact reconstruction can coexist without compromising either.

A reconstructed document that fails its checksum is considered corrupted, regardless of its semantic accuracy.

## What Llamarchive is not

- A retrieval-augmented generation system.
- A vector database.
- A conventional chatbot connected to a document collection.
- A system for circumventing copyright restrictions.
- A claim that neural networks are inherently superior to conventional storage.

## Open research questions

- How many reliably recoverable bits can each model parameter encode?
- Can dedicated archival training outperform conventional language-model memorisation?
- How does quantisation affect archival integrity?
- Can new documents be incorporated without corrupting previously encoded material?
- Can error-correcting mechanisms guarantee reconstruction?
- Is neural archival storage competitive with ZIP, Zstandard or other established compression algorithms?
- Does integrating semantic reasoning provide sufficient utility to justify additional storage overhead?

## Corpus policy

Experiments will use public-domain, synthetic, personally authored or appropriately licensed material.

## Local MVP

One shared transformer recovered three 256-byte excerpts. The 10,000-step
full-corpus run failed all three book checksums, with 7.02% byte accuracy
and zero exact blocks. See [results and edition hashes](RESULTS.md).

Run from the checkout in PowerShell on Workhorse with Python 3.11.
For CPU only, skip the CUDA wheel command.

```powershell
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py corpus.py
& $py -m unittest -v
& $py train.py toy check --block 8 --steps 100
& $py train.py toy check --block 8 --steps 150 --resume
& $py evaluate.py toy check
& $py train.py smoke check --steps 100
& $py evaluate.py smoke check
& $py train.py smoke longer --steps 500
& $py evaluate.py smoke longer
& $py evaluate.py full
```

Evaluation returns 1 on corruption, expected for the 100-step excerpt run.
Without a run name it measures only baselines. Use fresh run names. Resume
with identical options and a higher total step limit. Each save replaces
the latest training state (AdamW, model, sampling RNG, step, elapsed time,
settings and fingerprints) and exports the inference pair. Defaults are
2 layers, width 64, 4 heads, 16-byte blocks, batch 16 sampled uniformly
with replacement, learning rate 0.003, seed 42, 200 steps, save every 100
steps and two CPU threads. See --help for overrides. Auto prefers CUDA.
Full training on CPU requires explicit --device cpu.

### Standalone retrieval

Copy decode.py and both files from runs/smoke/longer/artifact into an
empty offline directory. In that directory in the same PowerShell session run

```powershell
& $py -I decode.py . frankenstein block.bin --offset 16 --length 16
& $py -I decode.py . alice alice.bin
& $py -I decode.py . pride pride.bin
& $py -I decode.py . all generated
```

The artifact contains model.safetensors and archive.json (dimensions and
lengths). IDs alice, frankenstein and pride map to 0, 1 and 2. Each input
adds an ID embedding and a linear projection of the 32 unsigned bits of
the starting byte offset, least significant bit first. Positions reset each
block. Context spans B inputs, starting with 256 then up to B-1 prior bytes.
Training masks future positions and ignores padded targets. Inference uses
only greedy predictions over 0–255 after the start token. Lengths bound
requests and trim final blocks. Unaligned reads regenerate enclosing blocks.

Evaluation starts a fresh Python process in a temporary directory with
only the decoder and artifact. A Python audit hook rejects direct data
file opens and network connections during this test. This checks accidental
dependencies without providing OS-level isolation. The parent reads the
originals after generation and saves outputs under the run's generated
directory. Wrong blocks of at least eight bytes found verbatim in other
documents are diagnostic only.

### Full experiment (10,000 steps)

PowerShell on Workhorse after setup above. To evaluate the existing run,
use only the second command. For a fresh run replace first in both commands
with a new run name.

```powershell
& $py train.py full first --device cuda --block 64 --width 128 --layers 4 --heads 4 --batch 16 --lr 0.001 --seed 42 --steps 10000 --every 500 --threads 2
& $py evaluate.py full first --device cuda --batch 16
```
