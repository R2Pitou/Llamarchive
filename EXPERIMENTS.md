# Local experiments and research roadmap

## Name and scope

Llamarchive is a pronounceable play on **LLM + archive**, not a reference architecture or a dependency on Meta's Llama family. The research is architecture-agnostic and does not require a pretrained model.

The question is whether neural network weights can function as a self-contained, verifiable archive, eventually with semantic access to their own contents. This is experimental research with lawful, public-domain, synthetic, authored or appropriately licensed corpora.

## Local-first approach

Start with a tiny network trained from scratch on commodity hardware, preferring CUDA acceleration where available. Retain CPU as an explicit fallback for development and smoke tests. Avoid downloading or fine-tuning a multi-billion-parameter model until a smaller experiment establishes whether the archival objective is achievable.

Unlike conventional language modelling, intentional overfitting of the archival corpus is desirable. The objective is exact reconstruction, not plausible continuation or generalisation to unseen documents.

Proposed stack:

| Component | Initial choice |
| --- | --- |
| Language | Python |
| Framework | PyTorch |
| First architectures | Tiny transformer; direct neural byte mapping |
| Encoding | Raw UTF-8 bytes (256 possible byte values) |
| Corpus | Public-domain plain-text books and synthetic controls |
| Inference weight storage | SafeTensors |
| Integrity verification | SHA-256 |
| Compression baselines | ZIP and Zstandard |

No hosted inference or training API is required for the initial experiments.

## Corpus candidates

Start with a page, then a chapter, then complete books:

- [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), Lewis Carroll (1865).
- [Frankenstein](https://www.gutenberg.org/ebooks/84), Mary Shelley (1818).
- [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342), Jane Austen (1813).

Use a clearly identified plain-text edition and check its reuse terms. Document the source URL, retrieval date, edition, licence, byte length and SHA-256. Decide whether source headers, footers and line endings are included before hashing. The archived object is the resulting exact byte sequence, not an approximate transcription of a title.

Retain original files only for training and independent verification; they must not be accessible to the retrieval process.

## Experiment A: Addressed miniature transformer

Train a small, byte-level autoregressive transformer from scratch and condition training on document identifiers and offsets. Explore fixed-size independently generated blocks, rather than generating entire books in one unbroken continuation.

Conceptually:

```
retrieve(document_id, byte_offset, block_length) -> bytes
```

During evaluation, provide only document identifiers, offsets and permitted lengths; do not supply original text as a prefix or use ground-truth bytes to correct the model. Test free-running generation within each block and deterministic decoding. Independently addressed blocks limit error propagation across the document but do not themselves guarantee exactness.

An existing CPU-capable miniature character GPT implementation can serve as a reference, not necessarily the final architecture: [nanoGPT](https://github.com/karpathy/nanoGPT).

## Experiment B: Direct neural byte mapping

Train a small neural network to map a document identifier and integer byte position to a distribution over the 256 possible byte values. Decode by selecting the predicted byte.

```
f_theta(document_id, byte_position) -> byte
```

This is a non-autoregressive comparison architecture: individual errors do not propagate to later positions. It is not by itself a conversational language model, but can answer the more fundamental archival question without the overhead of a full transformer.

Compare the two architectures under identical corpus, parameter budget and verification conditions.

## Evaluation

- Byte accuracy and error count.
- Independently addressed block reconstruction rate.
- Whole-document SHA-256 match rate.
- Reconstruction throughput and random-access latency.
- Model size in parameters and actual on-disk bytes, including inference metadata and any auxiliary data needed for retrieval.
- Training time and peak RAM/VRAM.
- Compression ratio against the uncompressed corpus, ZIP and Zstandard.
- Cross-document interference and previously stored document integrity after adding new documents.
- FP32, FP16, INT8 and INT4 storage where applicable, with reconstruction retested after each quantisation step.

A document is accepted as losslessly recovered only when every byte matches. A 99.99% reconstruction rate is not a successful archive. Checksums detect corruption; they do not repair it.

Record deterministic, reproducible experiment configurations. Synthetic data, including seeded random bytes, can be useful controls to distinguish actual memorisation from prior linguistic knowledge and assess compression limits. Any stored seeds or correction data necessary for decoding count toward archival size.

Raw weight size in bytes is approximately:

```
parameters * bits_per_parameter / 8
```

Corpus size divided by the complete inference artifact size gives the storage compression ratio. Raw parameter estimates omit serialization, quantisation metadata and other overhead. Compression claims are meaningful only after exact reconstruction.

## Proposed milestones

| Milestone | Test |
| --- | --- |
| v0.0.1 | Reconstruct one page |
| v0.0.2 | Reconstruct one chapter |
| v0.0.3 | Reconstruct one complete book |
| v0.0.4 | Reconstruct multiple books independently |
| v0.0.5 | Quantisation and compression benchmarks |
| v0.0.6 | Semantic queries without sacrificing archival fidelity |

Milestones are research objectives, not promises of successful implementation.

## Local hardware assessment

Before choosing parameter count, batch size, context length or training duration, establish the available CPU, RAM, GPU and dedicated VRAM. For Windows:

```powershell
Get-CimInstance Win32_Processor | Select-Object Name
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-CimInstance Win32_VideoController | Select-Object Name
```

For NVIDIA GPUs:

```powershell
nvidia-smi
```

Select the appropriate CUDA-enabled build from [PyTorch's installation guide](https://pytorch.org/get-started/locally/) when supported by the installed GPU and drivers. Prefer CUDA for training, evaluation and inference, report the selected device and available VRAM, and keep a CPU fallback for smoke tests. Do not silently fall back to CPU for full-corpus training. Start with a deliberately small experiment; increase model size only when measurements justify the additional compute and memory.

## Research boundary

The experiment is not an external document store hidden behind a model interface. The original corpus must not be available during retrieval, and any auxiliary data that contributes to reconstruction must be explicitly declared and measured.

No claims of lossless neural archival or efficient storage are made until the relevant experiments succeed.
