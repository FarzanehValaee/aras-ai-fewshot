"""BIRD Dev question projection and reference fields."""


def question_fields(row, *, evidence):
    question_id = row["question_id"]
    if type(question_id) is not int or question_id < 0:
        raise ValueError(f"Invalid BIRD question_id: {question_id!r}")
    result = {"source_question_id": question_id}
    if evidence:
        result["evidence"] = str(row.get("evidence") or "")
    return result


def reference_sql(row):
    return str(row["SQL"])


