/**
 * Embed queries and documents with the ONNX model under onnxruntime-web (the WASM
 * runtime browsers use), driven by bun. Downloads the fp16 model + tokenizer from
 * the Hugging Face Hub (model cached in ./.model-cache after the first run) and
 * prints the query/document similarities.
 *
 *     bun install && bun run embed.ts
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { AutoTokenizer } from "@huggingface/transformers";

const REPO = "dsaad68/LFM2.5-Embedding-350M-ONNX-fp16"; // or ...-int8
const MODEL_URL = `https://huggingface.co/${REPO}/resolve/main/onnx/model.onnx`;
const CACHE = join(dirname(fileURLToPath(import.meta.url)), ".model-cache", "model.onnx");

const QUERIES = ["How do I reset my password?"];
const DOCUMENTS = [
  "To reset your password, click 'Forgot password' on the sign-in page.",
  "The Eiffel Tower is located in Paris, France.",
];

// onnxruntime-web returns fp16 tensors as Uint16Array; JS has no native float16.
function halfToFloat(h: number): number {
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * 2 ** -14 * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -1 : 1) * Infinity;
  return (s ? -1 : 1) * 2 ** (e - 15) * (1 + f / 1024);
}
const toF32 = (d: ort.Tensor["data"]): Float32Array =>
  d instanceof Float32Array ? d
  : d instanceof Uint16Array ? Float32Array.from(d, halfToFloat)
  : Float32Array.from(d as ArrayLike<number>, Number);

async function ensureModel(): Promise<Uint8Array> {
  if (existsSync(CACHE)) return new Uint8Array(readFileSync(CACHE));
  mkdirSync(dirname(CACHE), { recursive: true });
  console.log(`downloading ${MODEL_URL} (~711 MB, first run only) ...`);
  const buf = new Uint8Array(await (await fetch(MODEL_URL)).arrayBuffer());
  writeFileSync(CACHE, buf);
  return buf;
}

async function main(): Promise<void> {
  ort.env.wasm.numThreads = 1; // no cross-origin-isolation requirements under bun

  const tokenizer = await AutoTokenizer.from_pretrained(REPO);
  // Asymmetric retrieval model: prompt prefixes are required.
  const texts = [...QUERIES.map((q) => `query: ${q}`), ...DOCUMENTS.map((d) => `document: ${d}`)];
  const enc = await tokenizer(texts, { padding: true, truncation: true, max_length: 512 });
  const [batch, seqLen] = enc.input_ids.dims as [number, number];

  const session = await ort.InferenceSession.create(await ensureModel(), {
    executionProviders: ["wasm"],
  });
  const out = await session.run({
    input_ids: new ort.Tensor("int64", BigInt64Array.from(enc.input_ids.data, BigInt), [batch, seqLen]),
    attention_mask: new ort.Tensor("int64", BigInt64Array.from(enc.attention_mask.data, BigInt), [batch, seqLen]),
  });

  // `sentence_embedding` is already CLS-pooled + L2-normalized: dot == cosine.
  const emb = out["sentence_embedding"];
  const [, dim] = emb.dims as [number, number];
  const flat = toF32(emb.data);
  const vec = (i: number) => flat.slice(i * dim, (i + 1) * dim);

  for (let qi = 0; qi < QUERIES.length; qi++) {
    console.log(`query: ${QUERIES[qi]}`);
    const q = vec(qi);
    for (let di = 0; di < DOCUMENTS.length; di++) {
      const d = vec(QUERIES.length + di);
      let dot = 0;
      for (let k = 0; k < dim; k++) dot += q[k] * d[k];
      console.log(`  ${dot >= 0 ? "+" : ""}${dot.toFixed(4)}  ${DOCUMENTS[di]}`);
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
