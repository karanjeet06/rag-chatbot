import os
from dotenv import load_dotenv

load_dotenv()

DOCS_PATH = os.getenv("DOCS_PATH", "docs")
DB_PATH = os.getenv("DB_PATH", "db/chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-6-luna")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 5
SCORE_THRESHOLD = 0.3   # raise for stricter matches, lower if nothing is found
MAX_HISTORY = 10        # messages kept (5 question/answer pairs)
