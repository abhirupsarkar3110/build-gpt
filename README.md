# build-gpt

A from-scratch PyTorch implementation of a generative language model following Andrej Karpathy's *"Let's build GPT: from scratch, in code, spelled out"* lecture, trained on the Tiny Shakespeare dataset.

## Overview

This repository documents an incremental build of a decoder-only Transformer (GPT) in pure PyTorch without high-level NLP abstractions. The codebase starts with a character-level tokenizer and a baseline Bigram language model, establishing the core data-loading, cross-entropy loss, `AdamW` optimization, and autoregressive token-sampling pipeline before scaling up to causal self-attention and stacked Transformer blocks.

## Features

- **Character-Level Tokenizer:** Extracts the sorted vocabulary of 65 unique characters from `input.txt` and builds `stoi` (string-to-integer) and `itos` (integer-to-string) lookup mappings for `encode` and `decode`.
- **Batch Context Loader (`get_batch`):** Samples random contiguous chunks of length `block_size` (`T`) across mini-batches (`B`) and pairs every prefix with its 1-step shifted target token.
- **Bigram Language Model (`BigramLanguageModel`):** Uses an `nn.Embedding(vocab_size, vocab_size)` lookup table to map `(B, T)` token indices directly into `(B, T, C)` next-token logits and computes flattened cross-entropy loss (`F.cross_entropy`).
- **Autoregressive Text Generation (`generate`):** Iteratively predicts the next token from the final time step (`logits[:, -1, :]`), converts logits to probabilities via `F.softmax`, samples indices using `torch.multinomial`, and concatenates new tokens along `dim=1`.
- **AdamW Training Loop:** Trains model parameters using `torch.optim.AdamW` with gradient reset (`zero_grad(set_to_none=True)`), backpropagation (`loss.backward()`), and parameter updates (`step()`).

## Tech Stack

| Component | Technology | Details |
| :--- | :--- | :--- |
| Language | Python 3.11 | Core runtime |
| Deep Learning Framework | PyTorch (`torch` 2.15+) | Tensor operations, `nn.Module`, autograd, `AdamW` |
| Dataset | Tiny Shakespeare (`input.txt`) | 1,115,394 characters across a 65-character vocabulary |

## Project Structure

```text
build-gpt/
├── .gitignore        # Excludes .venv/, __pycache__/, and *.pyc files
├── input.txt         # Tiny Shakespeare training corpus
└── train.py          # Tokenizer, batch sampler, Bigram model, training loop, and generator
