"""Spider 2.0-Lite question identity and execution dialect."""

import re


SUBSETS = ("sqlite", "bigquery", "snowflake", "all")


def dialect(instance_id):
    if not isinstance(instance_id, str) or not re.fullmatch(r"[A-Za-z0-9_]+", instance_id):
        raise ValueError(f"Invalid Spider 2.0-Lite instance ID: {instance_id!r}")
    if instance_id.startswith("local"):
        return "sqlite"
    if instance_id.startswith(("bq", "ga")):
        return "bigquery"
    if instance_id.startswith("sf"):
        return "snowflake"
    raise ValueError(f"Unknown Spider 2.0-Lite dialect for {instance_id}")


def question_fields(row):
    instance = row["instance_id"]
    return {"instance_id": instance, "dialect": dialect(instance), "db_id": row["db"],
            "external_knowledge": row.get("external_knowledge")}


