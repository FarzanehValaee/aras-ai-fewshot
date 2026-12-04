"""
Same instruction and full schema for all five methods.
"""

from .sql_guard import SQL_GENERATION_RULES
PROMPT_VERSION = "aras-sql-v3-basic"

def sql_prompt(question, schema, examples=()):
    demos = "\n".join(f"Q: {ex.question}\nSQL: {ex.sql}" for ex in examples)
    return (f"Generate one read-only SQL query in sqlite. Return only SQL.\n"
            f"{SQL_GENERATION_RULES}\n\nSchema:\n{schema}\n"
            f"Plan:\n(none)\nBenchmark evidence:\n(none)\n"
            f"Examples:\n{demos or '(none)'}\nQuestion:\n{question}")
