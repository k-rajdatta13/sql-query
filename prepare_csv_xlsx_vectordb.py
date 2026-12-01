"""Step 2 (one time): embed data/for_upload/titanic_small.csv into ChromaDB for the RAG mode."""
from utils.load_config import LoadConfig
from utils.prepare_vectordb_from_csv_xlsx import PrepareVectorDBFromTabularData

if __name__ == "__main__":
    cfg = LoadConfig()
    PrepareVectorDBFromTabularData(cfg.vectordb_source_file, cfg).run_pipeline()
