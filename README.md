# LFM2.5-Embedding-350M — ONNX

ONNX export of [`LiquidAI/LFM2.5-Embedding-350M`](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M),
a 354M-parameter bidirectional LFM2 embedding model (hybrid short-conv + attention,
CLS pooling, 1024-dimensional sentence embeddings, `query:` / `document:` prompt
prefixes, 512-token max sequence length).

Runs on ONNX Runtime (CPU and GPU), onnxruntime-web (WASM and WebGPU), with no
PyTorch dependency. Each graph has **two outputs**: `sentence_embedding`
(CLS-pooled + L2-normalized — use this for retrieval) and `last_hidden_state`
(raw token embeddings).

> The model files live in [**Releases**](../../releases/latest) and on Hugging Face —
> this git tree only holds docs and examples.

## Get the model

**Hugging Face** (recommended for Python/JS — tokenizer and configs come along):

| Repo | Precision | Size | Min cosine vs PyTorch reference |
|------|-----------|------|--------------------------------|
| [`dsaad68/LFM2.5-Embedding-350M-ONNX-fp16`](https://huggingface.co/dsaad68/LFM2.5-Embedding-350M-ONNX-fp16) | fp16 | ~711 MB | 0.99976 |
| [`dsaad68/LFM2.5-Embedding-350M-ONNX-int8`](https://huggingface.co/dsaad68/LFM2.5-Embedding-350M-ONNX-int8) | int8 (dynamic weight quant) | ~356 MB | ~0.989 on ARM, ~0.965 on x86-64* |

*int8 accuracy is CPU-dependent (ONNX Runtime integer kernels differ by architecture);
retrieval ranking is preserved on both. Need tight parity on x86 or GPU speed? Use fp16.

**GitHub release assets** (single files, good for curl/CI):

```bash
gh release download --repo dsaad68/LFM2.5-Embedding-350M-ONNX --pattern 'model_fp16.onnx'
gh release download --repo dsaad68/LFM2.5-Embedding-350M-ONNX --pattern 'configs.tar.gz'   # tokenizer + configs + LICENSE
# or: curl -LO https://github.com/dsaad68/LFM2.5-Embedding-350M-ONNX/releases/latest/download/model_fp16.onnx
```

Both models are self-contained single `.onnx` files — no external-data sidecars.

## Quick start

**Prompt prefixes are required**: prepend `query: ` to queries and `document: ` to
passages (with sentence-transformers, pass `prompt_name="query"` / `"document"` instead).

### sentence-transformers (Python)

```python
from sentence_transformers import SentenceTransformer  # needs optimum[onnxruntime]

model = SentenceTransformer("dsaad68/LFM2.5-Embedding-350M-ONNX-fp16",
                            backend="onnx", trust_remote_code=True)
q = model.encode(["How do I reset my password?"], prompt_name="query",
                 normalize_embeddings=True)
d = model.encode(["Click 'Forgot password' on the sign-in page."],
                 prompt_name="document", normalize_embeddings=True)
print(q @ d.T)
```

### Raw ONNX Runtime (Python) and onnxruntime-web (TypeScript)

See [`examples/`](examples/) — both download the model from the Hub and print
query/document similarities:

```bash
python examples/embed.py          # onnxruntime + transformers tokenizer
cd examples && bun install && bun run embed.ts   # onnxruntime-web (WASM) under bun
```

## How it was built

Exported with `torch.onnx.export` (opset 17, dynamic batch + sequence axes) from the
upstream remote-code `Lfm2BidirectionalModel`, parity-gated in CI against the PyTorch
reference on every publish (fp16 cosine ≥ 0.999, int8 ≥ 0.985, retrieval ranking
equality). Export tooling, CI workflow, and the full rationale for shipped precisions:
[`dsaad68/liquid-embedding-onnx`](https://github.com/dsaad68/liquid-embedding-onnx).

## License

The model weights are redistributed under the [LFM Open License v1.0](LICENSE),
unchanged from the original
[LiquidAI/LFM2.5-Embedding-350M](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M)
release. All credit for the model itself goes to [Liquid AI](https://www.liquid.ai/);
this repository only distributes an ONNX conversion.
