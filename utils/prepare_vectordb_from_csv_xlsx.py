"""Embed each row of a CSV/XLSX as text and store it in ChromaDB (for the RAG chat mode)."""
from pathlib import Path

import pandas as pd


class PrepareVectorDBFromTabularData:
    def __init__(self, file_directory, appcfg) -> None:
        self.file_directory = Path(file_directory)
        self.cfg = appcfg

    def _load_dataframe(self) -> pd.DataFrame:
        if self.file_directory.suffix.lower() == ".csv":
            return pd.read_csv(self.file_directory)
        return pd.read_excel(self.file_directory)

    @staticmethod
    def _row_to_text(row: pd.Series) -> str:
        # "PassengerId: 1, Survived: 0, Name: Braund..." - one row becomes one searchable document
        return ", ".join(f"{col}: {val}" for col, val in row.items())

    def run_pipeline(self):
        df = self._load_dataframe()
        docs = [self._row_to_text(r) for _, r in df.iterrows()]
        print(f"Embedding {len(docs)} rows with {self.cfg.embedding_model_name} ...")
        vectors = self.cfg.embeddings.embed_documents(docs)

        client = self.cfg.chroma_client
        try:  # rebuild from scratch so re-running does not duplicate rows
            client.delete_collection(self.cfg.collection_name)
        except Exception:
            pass
        collection = client.create_collection(name=self.cfg.collection_name)
        collection.add(
            ids=[f"row_{i}" for i in range(len(docs))],
            documents=docs,
            embeddings=vectors,
            metadatas=[{"source": self.file_directory.name, "row": i} for i in range(len(docs))],
        )
        print(f"Stored {collection.count()} rows in ChromaDB collection '{self.cfg.collection_name}'.")
