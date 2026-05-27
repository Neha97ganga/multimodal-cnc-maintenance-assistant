from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb

from pypdf import PdfReader

from sentence_transformers import SentenceTransformer

from .config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBED_MODEL_NAME,
    PDF_DIR,
    CHUNK_SIZE_WORDS,
    CHUNK_OVERLAP_WORDS,
)

from .utils import (
    normalize_whitespace,
    chunk_words,
)


@dataclass
class RetrievalItem:

    text: str

    source: str

    page: Optional[int] = None

    distance: Optional[float] = None


def read_pdf_pages(
    pdf_path: Path
) -> list[tuple[int, str]]:

    reader = PdfReader(str(pdf_path))

    pages = []

    for page_index, page in enumerate(
        reader.pages,
        start=1
    ):

        try:
            text = page.extract_text() or ""

        except Exception:
            text = ""

        text = normalize_whitespace(text)

        if text:
            pages.append(
                (page_index, text)
            )

    return pages


class CNCKnowledgeBase:

    def __init__(self):

        CHROMA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.collection = (
            self.client.get_or_create_collection(
                name=CHROMA_COLLECTION,
                metadata={
                    "hnsw:space": "cosine"
                },
            )
        )

        self.embedding_model = (
            SentenceTransformer(
                EMBED_MODEL_NAME
            )
        )

    def _embed(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        vectors = self.embedding_model.encode(
            texts,
            normalize_embeddings=True
        )

        return [
            vec.tolist()
            for vec in vectors
        ]

    def ingest_pdf(
        self,
        pdf_path: Path
    ) -> int:

        page_data = read_pdf_pages(pdf_path)

        if not page_data:
            return 0

        all_chunks = []
        all_ids = []
        all_metadatas = []

        for page_num, page_text in page_data:

            chunks = chunk_words(
                page_text,
                chunk_size=CHUNK_SIZE_WORDS,
                overlap=CHUNK_OVERLAP_WORDS,
            )

            for chunk_index, chunk in enumerate(chunks):

                chunk_id = (
                    f"{pdf_path.stem}"
                    f"-p{page_num}"
                    f"-c{chunk_index}"
                )

                all_chunks.append(chunk)

                all_ids.append(chunk_id)

                all_metadatas.append(
                    {
                        "source": pdf_path.name,
                        "page": page_num,
                        "chunk_index": chunk_index,
                    }
                )

        embeddings = self._embed(all_chunks)

        self.collection.add(
            ids=all_ids,
            documents=all_chunks,
            embeddings=embeddings,
            metadatas=all_metadatas,
        )

        return len(all_chunks)

    def ingest_folder(
        self,
        folder: Path = PDF_DIR
    ) -> dict[str, int]:

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        results = {}

        for pdf_path in folder.glob("*.pdf"):

            try:

                count = self.ingest_pdf(pdf_path)

                results[pdf_path.name] = count

            except Exception:

                results[pdf_path.name] = 0

        return results

    def search(
        self,
        query: str,
        top_k: int = 4
    ) -> list[RetrievalItem]:

        query = query.strip()

        if not query:
            return []

        query_embedding = (
            self._embed([query])[0]
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        items = []

        documents = (
            results.get("documents") or [[]]
        )[0]

        metadatas = (
            results.get("metadatas") or [[]]
        )[0]

        distances = (
            results.get("distances") or [[]]
        )[0]

        for doc, meta, dist in zip(
            documents,
            metadatas,
            distances
        ):

            items.append(
                RetrievalItem(
                    text=doc,
                    source=meta.get(
                        "source",
                        "unknown"
                    ),
                    page=meta.get("page"),
                    distance=dist,
                )
            )

        return items
    def count(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 0
   

    def is_empty(self) -> bool:
        return self.count() == 0