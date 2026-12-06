"""quota_probe.py — measure real token counts and check how batching hits the quota.

Run from rag-app/ (needs GOOGLE_API_KEY in .env, and `pip install google-genai python-dotenv`):

    python -m scripts.quota_probe                # uses data/
    python -m scripts.quota_probe --batch 20

What it does (about 3 API calls in total):
  1. Chunks data/ with app.chunk and takes an evenly spaced sample of chunks.
  2. Asks the API for the token count of that sample (countTokens is documented as free
     and outside the embedding quota) and extrapolates to the full corpus -> minimum ingest time.
  3. Embeds ONE batch of N chunks in a single request.

BEFORE step 3, note "Gemini Embedding 1" RPD in AI Studio -> Rate limits. After the run, refresh it:
  * RPD went up by 1  -> a batch counts as one request: ingesting needs ~hundreds of requests.
  * RPD went up by N  -> every text counts: 13k chunks would take ~2 weeks on the free plan.
"""

import argparse
import os
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.chunk import chunk_dir

MODEL = "gemini-embedding-001"
TPM_BUDGET = 25_000          # stay under the 30k/min free-plan limit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--sample", type=int, default=200)
    args = ap.parse_args()

    load_dotenv()
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        print("GOOGLE_API_KEY missing (put it in .env)", file=sys.stderr)
        return 1
    client = genai.Client(api_key=key)

    chunks = chunk_dir(args.data)
    total_words = sum(c.words for c in chunks)
    step = max(1, len(chunks) // args.sample)
    sample = chunks[::step][: args.sample]
    sample_words = sum(c.words for c in sample)
    print(f"{len(chunks)} chunks, {total_words:,} words; sampling {len(sample)} chunks ({sample_words:,} words)")

    # 1) token count of the sample -> tokens per word -> whole corpus
    try:
        n_tok = client.models.count_tokens(model=MODEL, contents=[c.text for c in sample]).total_tokens
        ratio = n_tok / sample_words
        est = int(ratio * total_words)
        print(f"sample: {n_tok:,} tokens ({ratio:.2f} tokens/word) -> corpus ~ {est:,} tokens")
        print(f"minimum ingest time at {TPM_BUDGET:,} tokens/min: ~{est / TPM_BUDGET:.0f} min")
        per_chunk = est / len(chunks)
        print(f"avg {per_chunk:.0f} tokens/chunk -> up to ~{int(TPM_BUDGET / per_chunk)} chunks/min")
    except Exception as exc:
        print(f"count_tokens failed ({type(exc).__name__}: {exc}); skipping estimate")

    # 2) one batch request
    texts = [c.text for c in sample[: args.batch]]
    input("\nNote 'Gemini Embedding 1' RPD in AI Studio now, then press Enter to send ONE batch... ")
    t0 = time.monotonic()
    resp = client.models.embed_content(
        model=MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
    )
    dt = time.monotonic() - t0
    dims = len(resp.embeddings[0].values)
    print(f"sent 1 request with {len(texts)} texts -> {len(resp.embeddings)} embeddings of {dims} dims in {dt:.1f}s")
    print("Now refresh AI Studio -> Rate limits and compare RPD (+1 = batch counts once, +N = per text).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
