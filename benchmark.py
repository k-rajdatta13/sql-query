"""Benchmark: SQL chain vs LangChain SQL agent on the stored sales database.

For each question we know the correct SQL. We run the chain and the agent, take the SQL each one
actually executed, run it ourselves, and check whether it returns the same data as the correct SQL.
Run: python benchmark.py   (about 10 questions x 2 methods; a few cents with gpt-4o-mini)
"""
import sqlite3
import time

import pandas as pd

from utils.load_config import LoadConfig
from utils.sql_pipelines import build_sql_agent, build_sql_chain, last_agent_query, open_db

# (question, correct SQL) - the correct SQL was checked by hand against data/sqldb.db
QUESTIONS = [
    ("How many customers are there?",
     "SELECT COUNT(*) FROM customers"),
    ("How many markets are in the North zone?",
     "SELECT COUNT(*) FROM markets WHERE zone = 'North'"),
    ("What is the total sales quantity across all transactions?",
     "SELECT SUM(sales_qty) FROM transactions"),
    ("Which market name has the highest total sales amount?",
     """SELECT m.markets_name FROM transactions t JOIN markets m ON t.market_code = m.markets_code
        GROUP BY m.markets_name ORDER BY SUM(t.sales_amount) DESC LIMIT 1"""),
    ("What was the total sales amount in the year 2019?",
     "SELECT SUM(sales_amount) FROM transactions WHERE strftime('%Y', order_date) = '2019'"),
    ("List the names of the top 3 customers by total sales amount.",
     """SELECT c.custmer_name FROM transactions t JOIN customers c ON t.customer_code = c.customer_code
        GROUP BY c.custmer_name ORDER BY SUM(t.sales_amount) DESC LIMIT 3"""),
    ("How many distinct products were sold in the Chennai market?",
     """SELECT COUNT(DISTINCT t.product_code) FROM transactions t
        JOIN markets m ON t.market_code = m.markets_code WHERE m.markets_name = 'Chennai'"""),
    ("What is the average of the profit_margin_percentage column for transactions in the Mumbai market?",
     """SELECT AVG(t.profit_margin_percentage) FROM transactions t
        JOIN markets m ON t.market_code = m.markets_code WHERE m.markets_name = 'Mumbai'"""),
    ("Which zone has the lowest total sales quantity?",
     """SELECT m.zone FROM transactions t JOIN markets m ON t.market_code = m.markets_code
        WHERE m.zone <> '' GROUP BY m.zone ORDER BY SUM(t.sales_qty) ASC LIMIT 1"""),
    ("How many transactions were made by E-Commerce customers?",
     """SELECT COUNT(*) FROM transactions t JOIN customers c ON t.customer_code = c.customer_code
        WHERE c.customer_type = 'E-Commerce'"""),
]


def normalise(value):
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    return str(value).strip().lower()


def run_sql(con, sql):
    return [tuple(normalise(v) for v in row) for row in con.execute(sql).fetchall()]


def same_result(expected, got) -> bool:
    """Same number of rows, and every expected row's values appear in a matching returned row
    (extra columns such as a total next to a name are allowed; row order is ignored)."""
    if got is None or len(expected) != len(got):
        return False
    unused = list(got)
    for row in expected:
        match = next((g for g in unused if all(v in g for v in row)), None)
        if match is None:
            return False
        unused.remove(match)
    return True


def main():
    cfg = LoadConfig()
    db = open_db(cfg.sqldb_directory)
    con = sqlite3.connect(cfg.sqldb_directory)
    chain = build_sql_chain(cfg.langchain_llm, db, cfg.agent_llm_system_role)
    agent = build_sql_agent(cfg.langchain_llm, db, verbose=False)

    rows = []
    for question, gold_sql in QUESTIONS:
        expected = run_sql(con, gold_sql)
        for method in ("SQL chain", "SQL agent"):
            start = time.perf_counter()
            sql, got, error = None, None, ""
            try:
                if method == "SQL chain":
                    sql = chain.invoke({"question": question})["query"]
                else:
                    sql = last_agent_query(agent.invoke({"input": question}))
                got = run_sql(con, sql) if sql else None
            except Exception as e:
                error = f"{type(e).__name__}: {e}"[:120]
            rows.append({
                "question": question, "method": method,
                "correct": same_result(expected, got),
                "seconds": round(time.perf_counter() - start, 1),
                "sql": (sql or "").replace("\n", " "), "error": error,
            })
            print(f"[{'OK ' if rows[-1]['correct'] else 'BAD'}] {method:9s} | {question}")

    results = pd.DataFrame(rows)
    results.to_csv("benchmark_results.csv", index=False)
    summary = results.groupby("method").agg(accuracy=("correct", "mean"), avg_seconds=("seconds", "mean"))
    summary["accuracy"] = (summary["accuracy"] * 100).round(0).astype(int).astype(str) + "%"
    print(f"\nModel: {cfg.provider} / {cfg.model_name}")
    print(summary.round(1).to_string())
    print("\nDetails saved to benchmark_results.csv")


if __name__ == "__main__":
    main()
