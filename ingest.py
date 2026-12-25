import argparse
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config


def load_documents(docs_path=config.DOCS_PATH):
    root = Path(docs_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder '{docs_path}' does not exist.")
    documents = []
    for path in sorted(root.rglob("*")):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            documents.append(Document(page_content=text, metadata={"source": str(path)}))
        elif suffix == ".pdf":
            for number, page in enumerate(PdfReader(path).pages, 1):
                documents.append(Document(
                    page_content=page.extract_text() or "",
                    metadata={"source": str(path), "page": number},
                ))
    documents = [d for d in documents if d.page_content.strip()]
    if not documents:
        raise ValueError(f"No readable .txt, .md or .pdf files in '{docs_path}'.")
    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)


def main(rebuild=False):
    db_path = Path(config.DB_PATH)
    if db_path.exists():
        if not rebuild:
            print("Vector store already exists. Use --rebuild after changing docs.")
            return
    documents = load_documents()
    chunks = split_documents(documents)
    if db_path.exists():
        shutil.rmtree(db_path)
    Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(model=config.EMBEDDING_MODEL),
        persist_directory=config.DB_PATH,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"Stored {len(chunks)} chunks in {config.DB_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    main(parser.parse_args().rebuild)
