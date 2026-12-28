# Research notes: risks, capacity and falsifiable experiments

## Why this experiment exists

Llamarchive investigates whether a model can itself function as an archive, not simply retrieve a document from external storage. It is architecture-agnostic: the name is a pronounceable combination of LLM and archive, not a commitment to Meta's Llama models.

The distinction between distributing a document and distributing a computational artifact capable of reconstructing information is an interesting technical and policy question. It is not a claim of copyright immunity. This project will experiment only with public-domain, synthetic, personally authored or appropriately licensed material.

## Failure modes

1. **Reinventing indexed storage.** An array of weights that directly stores each original byte is a useful control, but not evidence of useful neural compression or semantic competence. Include a trivial byte lookup baseline.
2. **Insufficient capacity.** Neural weights may require more storage than the original corpus, let alone a conventionally compressed archive. Count all information necessary for reconstruction, including model configuration, tokeniser, document index, quantisation scales, decoder-specific auxiliary data and corrections.
3. **Confusing related compression research with the hypothesis.** Predictive models combined with entropy coding can compress data losslessly. That is different from making the weights themselves contain the archival payload. Such a hybrid is a legitimate comparison, but should be clearly labelled.
4. **Mistaking high accuracy for archival integrity.** A 99.99% byte accuracy on one million bytes still means 100 incorrect bytes. Only exact document reconstruction passes. Checksums detect corruption; they do not repair it.
5. **Conflating memorisation with semantic understanding.** Exact byte retrieval does not imply an ability to explain the text, and semantic competence does not imply exact recall. Evaluate those separately.
6. **Catastrophic forgetting.** Adding a document may change bytes in previously stored documents. Revalidate the full archive after updates, not just the new document. Compare retraining, isolated modules and other incremental strategies later.
7. **Numerical portability.** Greedy decoding alone is not a guarantee of identical output across hardware, software versions or quantisation formats. Define and preserve a reproducible decoder, and test reconstructed checksums across supported environments.
8. **Compute cost.** Measure training time, peak memory, retrieval speed and eventually energy costs, not just storage. Standard compression is a meaningful baseline.
9. **Ambiguous archival object.** Exact reconstruction of a defined UTF-8 text file is distinct from reproducing a PDF, EPUB, scanned page or edition with layout and graphics. The first experiment is scoped to specified text bytes.
10. **Unnecessary architectural complexity.** A transformer is not obligatory. A direct coordinate-to-byte model may be a more useful first experiment. A separate semantic model and neural archive may prove more practical; that outcome would be a research finding rather than evidence that an integrated LLM already works.

## Parameter capacity and precision

A parameter is a numerical value, not a collection of preallocated fields for grammar, reasoning and verbatim memory. Ordinary language models encode dataset-specific information across many weights.

Morris et al., [How much can language models memorize?](https://arxiv.org/abs/2505.24832), estimate approximately 3.6 bits of memorisation capacity per parameter in their tested GPT-style architectures. This is an empirical result, not a fixed theoretical maximum, guaranteed exact-retrieval capacity, or dedicated field within an individual weight. It should not be assumed to survive quantisation unchanged.

For illustration, one million parameters at 16 bits per parameter occupy about 2 MB of raw weight storage. If the measured memorisation density transferred unchanged, they would encode roughly 450 KB of dataset-specific information (3.6 million bits), not necessarily 450 KB of exactly reconstructible arbitrary bytes.

| Representation | Raw bits per parameter |
| --- | ---: |
| FP32 | 32 |
| FP16 / BF16 | 16 |
| INT8 | 8 |
| INT4 | 4 |
| Binary weights | 1 |
| Ternary weights | log2(3), about 1.585 in an ideal coding scheme |

Actual serialized sizes include overhead and may differ from theoretical bit packing.

A trivial control could store an ASCII byte as two 4-bit weight values. This proves nothing beyond ordinary information representation, but is useful as a baseline. The deeper question is whether a trainable computational representation can preserve exact information without merely disguising a byte array as a neural network.

### Experiments to consider

- Train at higher precision, then measure retrieval after quantisation.
- Train with simulated low-precision parameters through quantisation-aware training (QAT), rather than expecting post-training rounding to preserve memorised information.
- Compare discrete/binary/ternary weight ranges and explicit codebooks.
- Compare heterogeneous precision across layers or parameter groups.
- Investigate whether independently retrievable archival modules can coexist with shared semantic computation.
- Entropy-code the weights and account for the entire decoding artifact.
- Explore loss functions that combine correct byte classification with a confidence margin between the correct byte and competing predictions, encouraging robust retrieval.
- Sweep parameter count, architecture and precision under the same corpus and compute budgets.

These are hypotheses, not established improvements. A high-precision parameter is not necessarily more useful than a lower-precision one, and storage of arbitrary data cannot exceed the information capacity of the complete decoding artifact. Natural-language redundancy can permit compact representations.

## Measures of success

Distinguish measured information capacity from exact recovery metrics. For fully reconstructed corpora, report exact recovered bytes divided by parameter count and exact recovered bytes divided by the total serialized inference artifact size. Label these as empirical corpus-byte density measures, not a general measure of independent information: repetitive text may have much lower information content than its raw length. A failed reconstruction must never be reported as lossless compression.

Also report:

- Per-document and whole-corpus SHA-256 matches.
- Byte accuracy and error locations, including failed documents.
- Model and full artifact bytes; raw, ZIP and Zstandard corpus sizes.
- Training time, peak memory where available, retrieval throughput and random-access latency.
- Controlled random-data and repetitive-data comparisons to test whether any observed advantage is due to corpus structure.
- Behaviour after adding new documents and quantising weights.
- Semantic evaluation only when a semantic interface actually exists.

## Related research

- Morris et al., [How much can language models memorize?](https://proceedings.mlr.press/v306/morris26a.html) (2026).
- Delétang et al., [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) (ICLR 2024). A predictive model can be coupled with entropy coding for lossless compression; this differs from the weights-only archival goal.
- Ma et al., [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) (2024). Ternary weights demonstrate that computationally useful models need not use conventional full-precision weights; exact archival capacity is a separate question.
- [PyTorch: Quantization-Aware Training](https://docs.pytorch.org/ao/stable/workflows/qat.html).

## Research question

Under what conditions, if any, can neural network weights provide exact, independently addressable, computationally useful information storage, and what tradeoffs emerge against conventional lossless archival systems?

Negative results are valid results. The initial experiment should be small enough to disprove weak assumptions cheaply, rather than spending months training an unnecessarily large model.
