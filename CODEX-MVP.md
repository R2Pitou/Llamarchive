# MVP: Three-book neural archival training ground

## Objective

Build a small, GPU-first (CUDA-preferred) experiment to answer the question: can a single byte-level language model trained on Alice's Adventures in Wonderland, Frankenstein and Pride and Prejudice reproduce each book independently and exactly from its weights without confusing their contents?

This milestone is the experimental training and evaluation ground, not a claim that the architecture has sufficient capacity or will achieve exact reconstruction. An honest failed result is acceptable; a falsely reported successful result is not.

Read README.md, EXPERIMENTS.md and RESEARCH-NOTES.md before implementation.

## Scope and corpus

- Python and PyTorch. Prefer CUDA for training, evaluation and inference when available; retain CPU as an explicit fallback for development and smoke tests. Detect and report the selected device and available VRAM. Do not silently move full-corpus training to the CPU when CUDA is unavailable.
- Obtain the three public-domain books identified in EXPERIMENTS.md, using specified Project Gutenberg plain-text editions or user-supplied local copies of those editions. Document sources, edition identifiers, reuse terms, lengths and checksums.
- Make corpus preparation reproducible. Explicitly document whether any source headers, footers, encoding or line endings are transformed. Preserve and hash the exact byte sequences used for training.
- Use raw byte tokens (0-255) plus explicitly specified control tokens if needed. Do not rely on a pretrained tokenizer or model.
- Keep downloaded corpus files, trained weights, checkpoints and generated books out of Git. Do not download model weights or use paid APIs.

## Minimal architecture

Implement one small, randomly initialised decoder-only transformer that learns all three books together, conditioned on a distinct document ID and block position. Use configurable independently addressed blocks (e.g. 64 or 128 payload bytes). Train it to emit each block from the document ID and position, using standard teacher forcing during training. At inference, seed with the addressing information only; generate payload bytes autoregressively without ground-truth prefixes.

Encoding of book IDs and offsets must be unambiguous. Use a fixed, corpus-independent addressing scheme, not a table of per-block original text. Document all context and positional constraints. No separate per-book models.

A second direct coordinate-to-byte network is a later comparison if it would delay getting the transformer experiment running. Provide a trivial exact indexed-byte baseline and conventional ZIP and, if readily available, Zstandard sizes; do not confuse these with the neural result.

## CLI and workflow

Provide documented commands to:

1. Prepare and fingerprint the corpus.
2. Train a tiny smoke configuration using excerpts of all three books.
3. Train and checkpoint a configurable full three-book model on CUDA by default when available, or CPU only when explicitly selected.
4. Retrieve an addressed block or reconstruct an entire requested book using the saved inference artifact in an isolated inference path.
5. Evaluate each book separately against the original corpus, and report corpus-wide results and baseline sizes.

Use configurable model dimensions, context/block sizes, batch size, learning rate, seed, maximum steps or epochs, device selection and CPU thread limits. Size default batches conservatively for available VRAM and report CUDA memory use where available. Log training progress, support checkpoint/resume, and avoid consuming all available machine resources by default. Save inference weights with SafeTensors plus a minimal documented configuration and document index containing identifiers and lengths, not the original text. Keep the original hashes and corpus on the evaluator side; a hash or document length must not be used to reconstruct bytes.

## Critical three-book test

Train one shared model on Alice, Frankenstein and Pride and Prejudice. For each requested book, reconstruct by traversing all of its byte offsets in order with the correct document ID.

- Independently retrieve corresponding offsets from all three books; demonstrate the model uses the document ID.
- Query documents in alternating or random order, including repeated retrieval of Frankenstein before and after Alice, to detect cross-book interference or request-state leakage.
- Inference must operate with source files and the training dataset unavailable, without network access, retrieval database, cached text or corrections supplied by the evaluator.
- Perform free-running block generation; never feed correct preceding book content during verification.
- Evaluate each reconstructed book against the exact training bytes by length, SHA-256 and byte accuracy. Report mismatched positions and optionally small diagnostic excerpts from the lawful corpus. Check mismatched regions for matching passages in the other two books where practical; label this a diagnostic, not proof of the origin of every error.
- A 100% whole-document SHA-256 match for Frankenstein alone is useful, but the full archive passes only if all three books independently match.
- Do not hide truncation, missing blocks, invalid token outputs or failed hashes.

## Validation and deliverables

- Use a fixed-seed, bounded CUDA-preferred smoke test (CPU fallback if unavailable) with three distinct synthetic or public-domain excerpts and a fixed seed, verifying addressing, reconstruction plumbing and evaluation reporting. Do not require neural convergence to pass infrastructure tests.
- Add a small overfit sanity test on a deliberately tiny synthetic corpus with clearly distinct IDs. Report it separately from the real-book results.
- Test that retrieval still runs when source data is unavailable; ensure an intentional error fails verification.
- Report model parameter count, actual serialized inference artifact bytes, raw/ZIP/Zstandard corpus bytes where supported, per-book exactness, training elapsed time and reconstruction speed. Record environment and seed.
- Prepare the full three-book dataset if network/environment permits and provide runnable commands for the full experiment. A bounded smoke run is required; do not launch an unbounded full training job without explicit approval. Report actual results, not hypothetical performance.
- Update README with minimal installation/run instructions and commit changes. No UI, chat, semantic search, pretrained models, APIs, elaborate persistence system, premature custom GPU kernels or accelerator-specific optimization or quantisation work in this milestone.
- Keep public-domain-only corpus safeguards. Do not add copyrighted books or distribute training artifacts.
