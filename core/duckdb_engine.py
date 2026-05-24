import os
import re
import duckdb
import pandas as pd
from pathlib import Path
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.core.llms import LLM


DB_PATH = os.getenv("DUCKDB_PATH", "./data/genie.duckdb")

_SUMMARY_TERMS = {
    "summary", "summarize", "summarise", "overview", "describe",
    "about", "document", "file", "dataset", "data",
}


def get_duckdb_conn():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(DB_PATH)


def _quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _read_csv_resilient(file_path: str) -> pd.DataFrame:
    """Try common encodings; fall back to replacing bad bytes."""
    for enc in ("utf-8", "latin-1", "cp1252", "utf-16"):
        try:
            return pd.read_csv(file_path, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, Exception):
            continue
    return pd.read_csv(file_path, encoding="utf-8", errors="replace", low_memory=False)


def load_file_into_duckdb(file_path: str, table_name: str) -> str:
    """Load a CSV or Excel file into DuckDB. Returns the schema string."""
    conn = get_duckdb_conn()
    ext = Path(file_path).suffix.lower()

    if ext in (".csv", ".tsv"):
        df = _read_csv_resilient(file_path)
        conn.execute(
            f"CREATE OR REPLACE TABLE {_quote_ident(table_name)} AS SELECT * FROM df"
        )
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
        conn.execute(
            f"CREATE OR REPLACE TABLE {_quote_ident(table_name)} AS SELECT * FROM df"
        )
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    schema = get_table_schema(table_name, conn)
    conn.close()
    return schema


def get_table_schema(table_name: str, conn=None) -> str:
    close_after = conn is None
    if conn is None:
        conn = get_duckdb_conn()
    try:
        rows = conn.execute(f"DESCRIBE {_quote_ident(table_name)}").fetchall()
        columns = "\n".join(f"  {r[0]} ({r[1]})" for r in rows)
        return f"Table: {table_name}\nColumns:\n{columns}"
    finally:
        if close_after:
            conn.close()


def get_all_columns() -> dict[str, list[str]]:
    """Return {table_name: [col1, col2, ...]} for every table in DuckDB."""
    conn = get_duckdb_conn()
    try:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        result = {}
        for t in tables:
            cols = [r[0] for r in conn.execute(f"DESCRIBE {_quote_ident(t)}").fetchall()]
            result[t] = cols
        return result
    finally:
        conn.close()


def list_duckdb_tables() -> list[str]:
    conn = get_duckdb_conn()
    try:
        rows = conn.execute("SHOW TABLES").fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()


def run_duckdb_sql(sql_query: str) -> str:
    conn = get_duckdb_conn()
    try:
        result = conn.execute(sql_query)
        rows = result.fetchmany(50)
        cols = [d[0] for d in result.description]
        if not rows:
            return "Query returned no results."
        header = " | ".join(cols)
        divider = "-" * len(header)
        body = "\n".join(" | ".join(str(v) for v in row) for row in rows)
        return f"{header}\n{divider}\n{body}"
    except Exception as e:
        return f"SQL execution error: {e}"
    finally:
        conn.close()


_SQL_PROMPT = """\
You are a SQL expert. Given the DuckDB table schemas below, write a single \
valid DuckDB SQL query to answer the question. Return ONLY the SQL, no \
explanation, no markdown fences.

IMPORTANT RULES:
- ALWAYS include the FROM clause with the correct table name from the schema below.
- If a SELECT includes both aggregate expressions like COUNT/SUM/AVG and normal
  columns, include every normal column in GROUP BY.
- For "most", "highest", "top", or "which has the most" questions, sort the
  aggregate descending and use LIMIT 1 unless the user asks for a list.
- Use DuckDB syntax only.
- NEVER write SQL without a FROM clause.

Schema:
{schema}

Question: {question}
SQL:"""

_SQL_REPAIR_PROMPT = """\
The DuckDB SQL below failed. Rewrite it as one valid DuckDB SQL query that
answers the original question. Return ONLY the corrected SQL, no explanation,
no markdown fences.

Schema:
{schema}

Question: {question}

Failed SQL:
{sql}

DuckDB error:
{error}

Corrected SQL:"""

_SYNTH_PROMPT = """\
The user asked: "{question}"

SQL executed:
{sql}

Query results:
{results}

Provide a concise, natural-language answer based on the results above."""

_SUMMARY_PROMPT = """\
The user asked for a summary of the uploaded CSV/Excel data.

Data profile:
{profile}

Explain what the data appears to be about in concise natural language. Mention the
main columns, row counts, and any obvious themes from the sample values. Do not
refer to PDFs or vector search."""


def _is_summary_query(query: str) -> bool:
    words = set(re.findall(r"[a-z]+", str(query).lower()))
    return bool(words & _SUMMARY_TERMS)


def _clean_sql(sql_text: str) -> str:
    sql = str(sql_text).strip()
    sql = re.sub(r"^```(?:sql)?", "", sql, flags=re.IGNORECASE).strip()
    sql = re.sub(r"```$", "", sql).strip()
    return sql.rstrip(";") + ";"


def _is_sql_error(results: str) -> bool:
    return str(results).startswith("SQL execution error:")


def summarize_tables(table_names: list[str] | None = None) -> str:
    conn = get_duckdb_conn()
    try:
        tables = table_names or list_duckdb_tables()
        if not tables:
            return "No CSV/Excel data loaded yet. Please upload a file first."

        sections = []
        for table in tables:
            quoted = _quote_ident(table)
            row_count = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
            schema_rows = conn.execute(f"DESCRIBE {quoted}").fetchall()
            columns = [f"{r[0]} ({r[1]})" for r in schema_rows]
            sample_df = conn.execute(f"SELECT * FROM {quoted} LIMIT 5").fetchdf()
            sample = sample_df.to_string(index=False, max_colwidth=80)
            sections.append(
                f"Table: {table}\n"
                f"Rows: {row_count}\n"
                f"Columns: {', '.join(columns)}\n"
                f"Sample rows:\n{sample}"
            )
        return "\n\n".join(sections)
    finally:
        conn.close()


def get_table_profile(table_name: str) -> dict:
    conn = get_duckdb_conn()
    try:
        quoted = _quote_ident(table_name)
        row_count = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
        schema_rows = conn.execute(f"DESCRIBE {quoted}").fetchall()
        columns = [{"name": r[0], "type": r[1]} for r in schema_rows]

        null_counts = {}
        for col in columns:
            col_name = col["name"]
            null_counts[col_name] = conn.execute(
                f"SELECT COUNT(*) FROM {quoted} WHERE {_quote_ident(col_name)} IS NULL"
            ).fetchone()[0]

        sample_df = conn.execute(f"SELECT * FROM {quoted} LIMIT 5").fetchdf()
        numeric_columns = [
            c["name"] for c in columns
            if any(t in c["type"].upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL"))
        ]
        text_columns = [
            c["name"] for c in columns
            if any(t in c["type"].upper() for t in ("VARCHAR", "TEXT", "STRING"))
        ]
        date_columns = [
            c["name"] for c in columns
            if any(t in c["type"].upper() for t in ("DATE", "TIME"))
        ]

        return {
            "table": table_name,
            "rows": row_count,
            "columns": columns,
            "null_counts": null_counts,
            "sample": sample_df,
            "numeric_columns": numeric_columns,
            "text_columns": text_columns,
            "date_columns": date_columns,
        }
    finally:
        conn.close()


def suggest_table_questions(table_name: str, label: str | None = None) -> list[str]:
    profile = get_table_profile(table_name)
    display_name = label or table_name
    questions = [
        f"What is {display_name} about?",
        f"Show me the first 10 rows from {display_name}.",
    ]

    if profile["numeric_columns"]:
        col = profile["numeric_columns"][0]
        questions.append(f"What are the average, minimum, and maximum values of {col}?")
    if profile["text_columns"]:
        col = profile["text_columns"][0]
        questions.append(f"What are the most common values in {col}?")
    if profile["date_columns"]:
        col = profile["date_columns"][0]
        questions.append(f"How does the data change over time by {col}?")

    return questions[:4]


class DuckDBQueryEngine(CustomQueryEngine):
    llm: LLM
    schemas: str = ""
    tables: list[str] = []

    def custom_query(self, query_str: str) -> str:
        schemas = self.schemas
        if not schemas:
            tables = list_duckdb_tables()
            if not tables:
                return "No CSV/Excel data loaded yet. Please upload a file first."
            schemas = "\n\n".join(get_table_schema(t) for t in tables)

        if _is_summary_query(query_str):
            profile = summarize_tables(self.tables)
            answer = self.llm.complete(_SUMMARY_PROMPT.format(profile=profile))
            return f"**[DuckDB Summary]**\n\n{answer}"

        sql_response = self.llm.complete(
            _SQL_PROMPT.format(schema=schemas, question=query_str)
        )
        generated_sql = _clean_sql(sql_response)

        results = run_duckdb_sql(generated_sql)

        if _is_sql_error(results):
            repair_response = self.llm.complete(
                _SQL_REPAIR_PROMPT.format(
                    schema=schemas,
                    question=query_str,
                    sql=generated_sql,
                    error=results,
                )
            )
            repaired_sql = _clean_sql(repair_response)
            repaired_results = run_duckdb_sql(repaired_sql)
            if not _is_sql_error(repaired_results):
                generated_sql = repaired_sql
                results = repaired_results

        answer = self.llm.complete(
            _SYNTH_PROMPT.format(
                question=query_str, sql=generated_sql, results=results
            )
        )
        return f"**[DuckDB]**\n\n{answer}\n\n---\n*SQL used:* `{generated_sql}`"


def build_duckdb_engine(
    llm: LLM, schemas: str = "", tables: list[str] | None = None
) -> DuckDBQueryEngine:
    return DuckDBQueryEngine(llm=llm, schemas=schemas, tables=tables or [])
