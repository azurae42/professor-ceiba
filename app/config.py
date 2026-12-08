"""config.py — settings read from the environment / .env (never hard-code the key)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "chroma"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "pokedex")

# Free plan (gemini-embedding-001): 100 requests (= texts!) per minute, 30k tokens per minute,
# 1000 texts per day. We stay a little under. With billing enabled raise these in .env, e.g.
#   EMBED_RPM=1500   EMBED_TPM=800000
EMBED_RPM = int(os.getenv("EMBED_RPM", "90"))
EMBED_TPM = int(os.getenv("EMBED_TPM", "25000"))

GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.1-flash-lite")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", ROOT / "uploads"))

# Retrieval / answering
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.65"))   # cosine similarity of the best chunk; calibrate with scripts/calibrate.py
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "700"))
