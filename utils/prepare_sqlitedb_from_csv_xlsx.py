"""Load every CSV/XLSX in a folder into one SQLite database (one table per file / per Excel sheet)."""
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, inspect

from utils.upload_file import table_name_from


class PrepareSQLFromTabularData:
    def __init__(self, files_dir, db_path: str) -> None:
        self.files_dir = Path(files_dir)
        self.engine = create_engine(f"sqlite:///{db_path}")
        self.files = sorted(f for f in os.listdir(self.files_dir)
                            if f.lower().endswith((".csv", ".xlsx", ".xls")))
        print("Files found:", self.files)

    def _load_files(self):
        for name in self.files:
            path = self.files_dir / name
            if name.lower().endswith(".csv"):
                frames = {table_name_from(name): pd.read_csv(path)}
            else:  # every sheet of an Excel file becomes its own table
                frames = {table_name_from(sheet): df
                          for sheet, df in pd.read_excel(path, sheet_name=None).items()}
            for table, df in frames.items():
                df.to_sql(table, self.engine, index=False, if_exists="replace")
                print(f"  {name} -> table '{table}' ({len(df)} rows)")

    def _validate_db(self):
        print("Tables in SQL DB:", inspect(self.engine).get_table_names())

    def run_pipeline(self):
        self._load_files()
        self._validate_db()
