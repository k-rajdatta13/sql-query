"""Routes each chat message to one of the 4 modes and returns the updated chat history."""
import os
from typing import List, Tuple

from utils.load_config import LoadConfig
from utils.sql_pipelines import build_sql_agent, build_sql_chain, open_db

APPCFG = LoadConfig()


def _reply(chatbot: List, message: str, text: str) -> Tuple[str, List]:
    chatbot.append({"role": "user", "content": message})
    chatbot.append({"role": "assistant", "content": text})
    return "", chatbot


class ChatBot:
    @staticmethod
    def respond(chatbot: List, message: str, chat_type: str, app_functionality: str) -> Tuple[str, List]:
        if not message or not message.strip():
            return "", chatbot
        if app_functionality != "Chat":
            return _reply(chatbot, message, "Switch 'App functionality' to 'Chat' to ask questions.")

        try:
            # ---- Mode 1: SQL chain on the stored SQL database (AtliQ sales data) ----
            if chat_type == "Q&A with stored SQL-DB":
                if not os.path.exists(APPCFG.sqldb_directory):
                    return _reply(chatbot, message, "SQL DB does not exist. Expected data/sqldb.db.")
                chain = build_sql_chain(APPCFG.langchain_llm, open_db(APPCFG.sqldb_directory),
                                        APPCFG.agent_llm_system_role)
                out = chain.invoke({"question": message})
                response = f"{out['answer']}\n\n**SQL used:**\n```sql\n{out['query']}\n```"
                if str(out["result"]).startswith("Error"):  # the query failed in the database
                    response += f"\n\n**Database error:** {out['result'][:300]}"

            # ---- Modes 2 & 3: SQL agent on a DB built from CSV/XLSX files ----
            elif chat_type in ("Q&A with Uploaded CSV/XLSX SQL-DB", "Q&A with stored CSV/XLSX SQL-DB"):
                if chat_type == "Q&A with Uploaded CSV/XLSX SQL-DB":
                    path = APPCFG.uploaded_files_sqldb_directory
                    missing = "No uploaded data yet. Set 'App functionality' to 'Process files' and upload a CSV/XLSX."
                else:
                    path = APPCFG.stored_csv_xlsx_sqldb_directory
                    missing = "Stored CSV/XLSX DB not found. Run: python prepare_csv_xlsx_sqlitedb.py"
                if not os.path.exists(path):
                    return _reply(chatbot, message, missing)
                db = open_db(path)
                print("Tables:", db.get_usable_table_names())
                agent = build_sql_agent(APPCFG.langchain_llm, db)
                response = agent.invoke({"input": message})["output"]

            # ---- Mode 4: RAG over a CSV stored in ChromaDB ----
            elif chat_type == "RAG with stored CSV/XLSX ChromaDB":
                try:
                    collection = APPCFG.chroma_client.get_collection(name=APPCFG.collection_name)
                except Exception:
                    return _reply(chatbot, message,
                                  "Vector DB not found. Run: python prepare_csv_xlsx_vectordb.py")
                query_embedding = APPCFG.embeddings.embed_query(message)
                results = collection.query(query_embeddings=[query_embedding], n_results=APPCFG.top_k)
                rows = "\n".join(results["documents"][0])
                messages = [
                    ("system", APPCFG.rag_llm_system_role),
                    ("user", f"User's question: {message}\n\nRetrieved rows:\n{rows}"),
                ]
                response = APPCFG.langchain_llm.invoke(messages).content
            else:
                response = f"Unknown chat type: {chat_type}"
        except Exception as e:  # show errors in the chat instead of crashing the UI
            response = f"Error: {type(e).__name__}: {e}"

        return _reply(chatbot, message, response)
