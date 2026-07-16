# Examples

Both examples download the fp16 model + tokenizer from the Hugging Face Hub
(cached after the first run — the model is ~711 MB) and print query/document
cosine similarities. Switch `REPO` to `...-int8` at the top of either file to try
the int8 model.

## Python — raw ONNX Runtime

```bash
pip install onnxruntime transformers huggingface_hub numpy
python embed.py
```

## TypeScript — onnxruntime-web (WASM) via bun

```bash
bun install
bun run embed.ts
```

Expected output shape (numbers vary slightly by platform):

```
query: How do I reset my password?
  +0.6797  To reset your password, click 'Forgot password' on the sign-in page.
  +0.0019  The Eiffel Tower is located in Paris, France.
```
