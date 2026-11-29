"""Readable prompts shared by notebooks and the experiment runner."""
from aras_text2sql.sql_guard import SQL_GENERATION_RULES

PROMPT_VERSION = "aras-sql-v2"


def sql_prompt(question, schema, examples=(), *, dialect="sqlite", evidence="", plan="", ranking_hint=""):
    demonstrations = "\n".join(f"Q: {ex.user_question}\nSQL: {ex.ideal_sql}" for ex in examples)
    return (
        f"Generate one read-only SQL query in {dialect}. Return only SQL.\n"
        f"{SQL_GENERATION_RULES}\n{ranking_hint}\nSchema:\n{schema}\n"
        f"Plan:\n{plan or '(none)'}\nBenchmark evidence:\n{evidence or '(none)'}\n"
        f"Examples:\n{demonstrations or '(none)'}\nQuestion:\n{question}"
    )


def repair_prompt(question, schema, sql, error, *, dialect="sqlite", evidence=""):
    return (sql_prompt(question, schema, dialect=dialect, evidence=evidence) +
            f"\nCorrect the failed SQL below. Return only corrected SQL.\nFailed SQL: {sql}\nError: {error}")
