import os
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
GROK_API_KEY = os.getenv("GROK_API_KEY", "your-grok-api-key-here")
LLM_MODEL_NAME = "grok-beta"
XAI_BASE_URL = "https://api.x.ai/v1"

# Search Parameters
TOP_K = 5
VECTOR_WEIGHT = 0.5
KEYWORD_WEIGHT = 0.5

