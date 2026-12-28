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

## Status

Concept and experimental research. No working archival model currently exists.

The objective is not to establish that the hypothesis is correct, but to establish whether it is.
