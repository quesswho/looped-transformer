# Looped Transformer

Research code for the BabyLM Strict-Small track: pretraining a small transformer on a fixed 10M-word corpus for 10 epochs.

## Architecture

A ~50M-parameter decoder-only transformer (depth 8, model dimension 512) with RoPE, SwiGLU MLPs, ResFormer-style value-embedding residuals, and a learned per-block mix of the residual stream and the token-embedding skip. Hidden matrices are optimized with Muon; embeddings, projections, and per-layer scalars with AdamW. Training combines a GPT-BERT causal/masked-LM hybrid objective, multi-token prediction, and stochastic weight averaging of the final checkpoint.

The main architectural change is weight-tied looped depth: the same block stack is applied twice per forward pass, so an 8-layer model runs at an effective depth of 16 while its parameter count stays exactly that of the depth-8 model. This idea goes back to Universal Transformers and ALBERT.

## Results

On the fixed 50M-parameter model and 10-epoch budget:

- Looping the block stack twice lowers val_bpb from 1.322 to 1.315 (replicated across two seeds) and raises zero-shot BLiMP to 71.7, improving every low-variance downstream benchmark, at zero additional parameters.
- This matches the downstream performance of a 100M-parameter, depth-12 model at half the parameters, paid for in compute rather than capacity.
- A tested extension that routes each sublayer's input over prior sublayer deltas, including across passes, was neutral to negative: the learned router collapses onto the embedding skip the model already carries and largely ignores the new cross-pass sources.

## Repository layout

- `prepare.py`: downloads the BabyLM 2026 Strict-Small corpus, builds parquet shards, trains a morphology-based tokenizer, and defines the dataloader and the bits-per-byte evaluation metric. Fixed; not touched during experiments.
- `train.py`: model, optimizer, and training loop. This is the file that changes during experimentation.

## Usage

```
python prepare.py
python train.py
```
