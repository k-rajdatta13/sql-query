"""Loads settings (configs/app_config.yml + .env) and creates the LLM, embedding model and ChromaDB client."""
import os
import shutil
from pathlib import Path

import chromadb
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent  # project folder, works from any working directory
load_dotenv(ROOT / ".env")


def here(relative_path: str) -> Path:
    return ROOT / relative_path


class LoadConfig:
    def __init__(self) -> None:
        with open(here("configs/app_config.yml"), encoding="utf-8") as cfg:
            app_config = yaml.safe_load(cfg)

        self.load_directories(app_config)
        self.load_llm_configs(app_config)
        self.load_models()
        self.load_chroma_client()
        self.load_rag_config(app_config)

        # Uncomment to start with an empty "uploaded files" DB on every run:
        # self.remove_directory(self.uploaded_files_sqldb_directory)

    # ---------- paths ----------
    def load_directories(self, app_config):
        d = app_config["directories"]
        self.stored_csv_xlsx_directory = here(d["stored_csv_xlsx_directory"])
        self.sqldb_directory = str(here(d["sqldb_directory"]))
        self.uploaded_files_sqldb_directory = str(here(d["uploaded_files_sqldb_directory"]))
        self.stored_csv_xlsx_sqldb_directory = str(here(d["stored_csv_xlsx_sqldb_directory"]))
        self.persist_directory = str(here(d["persist_directory"]))
        self.vectordb_source_file = here(d["vectordb_source_file"])

    # ---------- LLM settings ----------
    def load_llm_configs(self, app_config):
        c = app_config["llm_config"]
        self.provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        if self.provider == "gemini":
            self.model_name = c["gemini_chat_model"]
            self.embedding_model_name = c["gemini_embedding_model"]
        else:
            self.model_name = c["openai_chat_model"]
            self.embedding_model_name = c["openai_embedding_model"]
        self.temperature = c["temperature"]
        self.agent_llm_system_role = c["agent_llm_system_role"]
        self.rag_llm_system_role = c["rag_llm_system_role"]

    def load_models(self):
        """Chat model + embedding model for the chosen provider (both are LangChain objects)."""
        if self.provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

            key = os.getenv("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is missing. Put it in the .env file.")
            self.langchain_llm = ChatGoogleGenerativeAI(
                model=self.model_name, temperature=self.temperature, google_api_key=key)
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model=self.embedding_model_name, google_api_key=key)
        else:
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings

            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is missing. Put it in the .env file.")
            self.langchain_llm = ChatOpenAI(
                model=self.model_name, temperature=self.temperature, api_key=key)
            self.embeddings = OpenAIEmbeddings(model=self.embedding_model_name, api_key=key)

    # ---------- vector DB ----------
    def load_chroma_client(self):
        self.chroma_client = chromadb.PersistentClient(path=self.persist_directory)

    def load_rag_config(self, app_config):
        self.collection_name = app_config["rag_config"]["collection_name"]
        self.top_k = app_config["rag_config"]["top_k"]

    @staticmethod
    def remove_directory(directory_path: str):
        """Delete a file or folder if it exists."""
        if os.path.isdir(directory_path):
            shutil.rmtree(directory_path)
        elif os.path.exists(directory_path):
            os.remove(directory_path)
