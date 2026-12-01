"""Step 1 (one time): build data/csv_xlsx_sqldb.db from the files in data/csv_xlsx/."""
from utils.load_config import LoadConfig
from utils.prepare_sqlitedb_from_csv_xlsx import PrepareSQLFromTabularData

if __name__ == "__main__":
    cfg = LoadConfig()
    PrepareSQLFromTabularData(cfg.stored_csv_xlsx_directory, cfg.stored_csv_xlsx_sqldb_directory).run_pipeline()
