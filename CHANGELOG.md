# Changelog

## v1.0.1 — 2026-07-17

- fp16 is now a **single self-contained file** (`model_fp16.onnx`, ~711 MB) — the
  v1.0.0 external-data sidecar (`model_fp16.onnx.data`) is gone. This fixes
  `InferenceSession` failing with *"External data path escapes model directory"*
  when loading from the Hugging Face hub cache (its snapshot/blob symlink layout
  trips ONNX Runtime's path validation).
- Hugging Face publishing split into per-precision repos:
  [fp16](https://huggingface.co/dsaad68/LFM2.5-Embedding-350M-ONNX-fp16) and
  [int8](https://huggingface.co/dsaad68/LFM2.5-Embedding-350M-ONNX-int8), each with
  the model at the ecosystem-default path `onnx/model.onnx` so
  `SentenceTransformer(repo, backend="onnx")` works without extra kwargs.
- Documented that int8 accuracy is CPU-dependent: min cosine vs the PyTorch
  reference ~0.989 on ARM but ~0.965 on x86-64 (ONNX Runtime dynamic-quant integer
  kernels differ by architecture; retrieval ranking preserved on both).
- Repo now carries README, LICENSE, CHANGELOG, and runnable Python + TypeScript
  examples.

## v1.0.0 — 2026-07-16

- Initial release: fp16 (graph + external-data sidecar) and int8 ONNX exports of
  `LiquidAI/LFM2.5-Embedding-350M`, plus `configs.tar.gz` (tokenizer, configs,
  LICENSE). Parity-gated in CI: fp16 min cosine 0.99976 vs the PyTorch reference,
  retrieval ranking preserved.
