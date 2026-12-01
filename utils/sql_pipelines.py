"""The two ways this project turns a question into SQL (shared by the chatbot and benchmark.py).

1. SQL chain  - one LLM call writes a query, we run it, a second LLM call phrases the answer.
2. SQL agent  - a LangChain agent that can list tables, read schemas, test queries and retry.
"""
import re
from operator import itemgetter

from langchain.chains import create_sql_query_chain
from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
from langchain_community.utilities import SQLDatabase
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough


def open_db(sqlite_path: str) -> SQLDatabase:
    # sample_rows_in_table_info: show the LLM 3 example rows of every table, which helps it pick columns
    return SQLDatabase.from_uri(f"sqlite:///{sqlite_path}", sample_rows_in_table_info=3)


def clean_sql(text: str) -> str:
    """LLMs sometimes wrap the query in ```sql fences or prefix it with 'SQLQuery:'. Strip that."""
    text = re.sub(r"```(?:sql)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*SQLQuery:\s*", "", text.strip(), flags=re.IGNORECASE)
    return text.strip().rstrip(";") + ";"


def build_sql_chain(llm, db: SQLDatabase, answer_template: str):
    """question -> SQL -> execute -> natural-language answer. Returns a dict with query, result, answer."""
    write_query = create_sql_query_chain(llm, db) | RunnableLambda(clean_sql)
    execute_query = QuerySQLDatabaseTool(db=db)
    answer = PromptTemplate.from_template(answer_template) | llm | StrOutputParser()
    return (
        RunnablePassthrough.assign(query=write_query)
        .assign(result=itemgetter("query") | execute_query)
        .assign(answer=answer)
    )


def build_sql_agent(llm, db: SQLDatabase, verbose: bool = True):
    """Tool-calling SQL agent. Intermediate steps are kept so we can see which SQL it finally ran."""
    return create_sql_agent(
        llm,
        db=db,
        agent_type="tool-calling",
        verbose=verbose,
        agent_executor_kwargs={"return_intermediate_steps": True, "handle_parsing_errors": True},
    )


def last_agent_query(agent_output: dict):
    """Return the last SQL the agent executed with the sql_db_query tool (None if it never ran one)."""
    query = None
    for action, _observation in agent_output.get("intermediate_steps", []):
        if getattr(action, "tool", "") == "sql_db_query":
            tool_input = action.tool_input
            query = tool_input.get("query") if isinstance(tool_input, dict) else str(tool_input)
    return query
