"""Embed queries and documents with the ONNX model via raw ONNX Runtime.

Downloads the fp16 model + tokenizer from the Hugging Face Hub (cached after the
first run) and prints the query/document similarity matrix.

    pip install onnxruntime transformers huggingface_hub numpy
    python embed.py
"""

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO = "dsaad68/LFM2.5-Embedding-350M-ONNX-fp16"  # or ...-int8

QUERIES = ["How do I reset my password?"]
DOCUMENTS = [
    "To reset your password, click 'Forgot password' on the sign-in page.",
    "The Eiffel Tower is located in Paris, France.",
]


def main() -> None:
    local = snapshot_download(REPO)
    tokenizer = AutoTokenizer.from_pretrained(local)
    session = ort.InferenceSession(f"{local}/onnx/model.onnx")

    # Asymmetric retrieval model: prompt prefixes are required.
    texts = [f"query: {q}" for q in QUERIES] + [f"document: {d}" for d in DOCUMENTS]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=512,
                    return_tensors="np")
    # `sentence_embedding` is already CLS-pooled + L2-normalized.
    (emb,) = session.run(
        ["sentence_embedding"],
        {"input_ids": enc["input_ids"].astype(np.int64),
         "attention_mask": enc["attention_mask"].astype(np.int64)},
    )
    emb = emb.astype(np.float32)  # fp16 model outputs fp16

    sims = emb[: len(QUERIES)] @ emb[len(QUERIES):].T  # unit vectors: dot == cosine
    for qi, query in enumerate(QUERIES):
        print(f"query: {query}")
        for di, doc in enumerate(DOCUMENTS):
            print(f"  {sims[qi, di]:+.4f}  {doc}")


if __name__ == "__main__":
    main()
