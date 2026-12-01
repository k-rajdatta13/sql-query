"""Turns uploaded CSV/XLSX files into tables in data/uploaded_files_sqldb.db."""
import os
import re
from typing import List, Tuple

import pandas as pd
from sqlalchemy import create_engine, inspect

from utils.load_config import LoadConfig

APPCFG = LoadConfig()


def table_name_from(path: str) -> str:
    """File name -> safe SQL table name (letters, digits, underscores)."""
    name = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"\W+", "_", name).strip("_").lower() or "uploaded_table"


class ProcessFiles:
    def __init__(self, files_dir: List, chatbot: List) -> None:
        self.files_dir = files_dir
        self.chatbot = chatbot
        self.engine = create_engine(f"sqlite:///{APPCFG.uploaded_files_sqldb_directory}")
        print("Number of uploaded files:", len(self.files_dir))

    def _process_uploaded_files(self) -> Tuple[str, List]:
        for file_dir in self.files_dir:
            ext = os.path.splitext(file_dir)[1].lower()
            if ext == ".csv":
                df = pd.read_csv(file_dir)
            elif ext in (".xlsx", ".xls"):
                df = pd.read_excel(file_dir)
            else:
                raise ValueError(f"Unsupported file type: {ext}")
            # replace: uploading the same file twice overwrites the table instead of crashing
            df.to_sql(table_name_from(file_dir), self.engine, index=False, if_exists="replace")
        tables = inspect(self.engine).get_table_names()
        print("Tables in uploaded-files DB:", tables)
        self.chatbot.append({"role": "assistant",
                             "content": f"Uploaded files are ready (tables: {', '.join(tables)}). "
                                        "Switch to 'Chat' + 'Q&A with Uploaded CSV/XLSX SQL-DB' and ask your question."})
        return "", self.chatbot

    def run(self) -> Tuple[str, List]:
        return self._process_uploaded_files()


class UploadFile:
    @staticmethod
    def run_pipeline(files_dir: List, chatbot: List, chatbot_functionality: str):
        if chatbot_functionality == "Process files":
            return ProcessFiles(files_dir=files_dir, chatbot=chatbot).run()
        chatbot.append({"role": "assistant",
                        "content": "To upload, first set 'App functionality' to 'Process files'."})
        return "", chatbot
