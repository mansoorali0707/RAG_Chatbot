"""Central settings. Override any of them with environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

# Optional: read settings and AWS credentials from rag-pdf-chat/.env.
# Variables already set in your shell win over the file (override=False).
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))        # max characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))  # characters shared between neighbours
TOP_K = int(os.getenv("TOP_K", 5))                    # chunks retrieved per question

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION = "pdf_chunks"

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
# Use a model (or inference profile ID) that is enabled for your account in Bedrock.
BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)
