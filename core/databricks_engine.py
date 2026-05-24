import os
from typing import Optional
from databricks import sql
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.core.llms import LLM


SCHEMA_CACHE: Optional[str] = None


def _get_connection():
    return sql.connect(
        server_hostname=os.getenv("DATABRICKS_SERVER_HOSTNAME"),
        http_path=os.getenv("DATABRICKS_HTTP_PATH"),
        access_token=os.getenv("DATABRICKS_TOKEN"),
    )


def get_flipkart_schema() -> str:
    global SCHEMA_CACHE
    if SCHEMA_CACHE:
        return SCHEMA_CACHE

    catalog = os.getenv("DATABRICKS_CATALOG", "workspace")
    schema = os.getenv("DATABRICKS_SCHEMA", "default")
    table = f"{catalog}.{schema}.flipkart_data"

    try:
        with _get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"DESCRIBE TABLE {table}")
                rows = cur.fetchall()
        columns = "\n".join(f"  {r[0]} ({r[1]})" for r in rows)
        SCHEMA_CACHE = f"Table: {table}\nColumns:\n{columns}"
    except Exception as e:
        SCHEMA_CACHE = f"Table: {table}\n(Schema unavailable: {e})"

    return SCHEMA_CACHE


def run_databricks_sql(sql_query: str) -> str:
    try:
        with _get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql_query)
                rows = cur.fetchmany(50)
                cols = [d[0] for d in cur.description]
        if not rows:
            return "Query returned no results."
        header = " | ".join(cols)
        divider = "-" * len(header)
        body = "\n".join(" | ".join(str(v) for v in row) for row in rows)
        return f"{header}\n{divider}\n{body}"
    except Exception as e:
        return f"SQL execution error: {e}"


_SQL_PROMPT = """\
You are a SQL expert. Given the table schema below, write a single valid \
Databricks SQL query to answer the question. Return ONLY the SQL query, \
no explanation, no markdown fences.

{schema}

Question: {question}
SQL:"""

_SYNTH_PROMPT = """\
You are a helpful data analyst. The user asked: "{question}"

SQL executed:
{sql}

Query results:
{results}

Provide a concise, natural-language answer based on the results above."""


class DatabricksQueryEngine(CustomQueryEngine):
    llm: LLM
    table_schema: str = ""

    def custom_query(self, query_str: str) -> str:
        schema = self.table_schema or get_flipkart_schema()

        sql_response = self.llm.complete(
            _SQL_PROMPT.format(schema=schema, question=query_str)
        )
        generated_sql = str(sql_response).strip()

        results = run_databricks_sql(generated_sql)

        answer = self.llm.complete(
            _SYNTH_PROMPT.format(
                question=query_str, sql=generated_sql, results=results
            )
        )
        return f"**[Databricks]**\n\n{answer}\n\n---\n*SQL used:* `{generated_sql}`"


def build_databricks_engine(llm: LLM) -> DatabricksQueryEngine:
    schema = get_flipkart_schema()
    return DatabricksQueryEngine(llm=llm, table_schema=schema)
