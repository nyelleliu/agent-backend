"""把演示语料写入应用的知识库（先停掉服务再运行）。"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chromadb
from dotenv import load_dotenv

from app.rag.embedding import open_collection
from app.rag.ingest import ingest_document
from evals.bench.data import DOCS

load_dotenv()
client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_data"))
collection = open_collection(client, "my_docs")

if collection.get(where={"source": "bench"})["ids"]:
    sys.exit("演示语料已存在")
for title, permission, text, _ in DOCS:
    ingest_document(collection, text, permission=permission, title=title, source="bench")
print(f"已写入 {len(DOCS)} 篇")
