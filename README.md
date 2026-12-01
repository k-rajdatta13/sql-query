# SQL Query Assistant

Ask questions about a database in plain English. The app turns the question into SQL with an LLM
(LangChain + OpenAI), runs it, and answers in words, showing the SQL it used.

## What it can do (4 chat modes)

| Chat type | Data | How it works |
|---|---|---|
| Q&A with stored SQL-DB | `data/sqldb.db`: AtliQ hardware sales (148k transactions, 5 tables) | **SQL chain**: LLM writes one query → run it → LLM phrases the answer |
| Q&A with stored CSV/XLSX SQL-DB | `data/csv_xlsx/*.csv` turned into SQLite | **SQL agent**: LLM can list tables, read schemas, test queries and retry |
| Q&A with Uploaded CSV/XLSX SQL-DB | files you upload in the UI | SQL agent on the uploaded tables |
| RAG with stored CSV/XLSX ChromaDB | `data/for_upload/titanic_small.csv`, one row = one embedding | semantic search in ChromaDB → LLM answers from the retrieved rows |

`benchmark.py` compares the SQL chain against the SQL agent on 10 questions with known correct SQL
(accuracy + time per question).

## Project structure

```
app.py                         Gradio web UI
benchmark.py                   chain vs agent benchmark
prepare_csv_xlsx_sqlitedb.py   one-time: CSV/XLSX folder -> SQLite
prepare_csv_xlsx_vectordb.py   one-time: CSV rows -> ChromaDB embeddings
configs/app_config.yml         paths, model names, prompts
utils/
  load_config.py               reads config + .env, creates LLM / embeddings / Chroma client
  sql_pipelines.py             SQL chain and SQL agent builders (shared by app and benchmark)
  chatbot.py                   routes a message to one of the 4 modes
  upload_file.py               uploaded CSV/XLSX -> SQLite tables
  prepare_*_from_csv_xlsx.py   logic behind the two prepare scripts
  ui_settings.py               like/dislike feedback
data/                          databases and sample files
```

## Run it (Windows, Git Bash)

```bash
cd sql-query-assistant
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env          # then open .env and paste your API key
python prepare_csv_xlsx_sqlitedb.py
python prepare_csv_xlsx_vectordb.py
python app.py                 # open http://127.0.0.1:7860
python benchmark.py           # optional: chain vs agent results
```
