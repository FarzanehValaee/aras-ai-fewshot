"""Build the four deterministic pools without reading questions, docs or gold."""
import argparse
from contextlib import closing
import sqlite3
from lite import DATA, ROOT, MODELS, SPECS, SQLiteData, examples, generation, private_module, file_hash
from aras_text2sql import sql_generator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cli = private_module("aras_text2sql.lite_pool", "src/aras_text2sql/pool_cli.py")
    cli.SpiderDataset = SQLiteData
    original = cli.pool_input_identity
    cli.pool_input_identity = lambda *a: dict(original(*a), adapter={
        f: file_hash(ROOT / "dev_spider2" / f) for f in ("lite.py", "00_prepare_pools.py")})
    settings = dict(generation(), data_dir="data/spider2", pools=SPECS)
    data = SQLiteData()
    # Quote identifiers that SQLite cannot read unquoted (reserved words).
    quote = sql_generator.quote_ident
    reserved = set()
    with closing(sqlite3.connect(":memory:")) as conn:
        for entry in data.tables.values():
            for name in entry["table_names_original"] + [col for _, col in entry["column_names_original"]]:
                if quote(name) == name:
                    try:
                        conn.execute(f"SELECT 1 AS {name}")
                    except sqlite3.Error:
                        reserved.add(name)
    sql_generator.quote_ident = lambda name: '"' + name + '"' if name in reserved else quote(name)
    try:
        if args.check:
            for db in data.tables:
                base = cli.synthesize(data, db, max_per_template=settings["max_per_template"],
                                      timeout=settings["sql_timeout"])
                print(db, len(examples(base["rows"], db)), "validated templates", flush=True)
        for model in args.model:
            spec = SPECS["deterministic_" + model]
            cli.prepare_pool(cli.generator_settings(settings, spec), ROOT / spec["path"],
                             "deterministic", check_only=args.check)
    finally:
        sql_generator.quote_ident = quote


if __name__ == "__main__":
    main()
