"""Loader fuer BEAVER (lokal in data/beaver/, siehe download_beaver.py).

Im Gegensatz zu spider_ent_data.py wird beim Import nichts geladen: die Daten
liegen nur nach dem Download vor.

Splits: dw, nova, neutron (Datenbanken) und dw_real. Die Spalten tables,
join_keys, column_mapping, domain_knowledge, sub_questions und sub_sqls sind
in den Parquet-Dateien Strings; get_beaver_questions() parst sie als JSON,
soweit moeglich.
"""
import json
import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.utils import create_schema_linker_input, parse_ddl

BEAVER_DIR = Path(__file__).resolve().parents[2] / "data" / "beaver"
SPLITS = ("dw", "nova", "neutron", "dw_real")
_JSON_FIELDS = ("tables", "join_keys", "column_mapping", "domain_knowledge",
                "sub_questions", "sub_sqls")


def _read_split(kind: str, split: str) -> pd.DataFrame:
    path = BEAVER_DIR / kind / "data" / f"{split}-00000-of-00001.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} fehlt. Zuerst `python -m src.data_loaders.download_beaver` ausfuehren."
        )
    return pd.read_parquet(path)


def _maybe_json(value):
    if not isinstance(value, str) or not value.strip():
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


@lru_cache(maxsize=None)
def get_beaver_questions(split: str) -> list[dict]:
    """Fragen mit Gold-SQL und Annotationen (Tabellen, Join Keys, Column Mapping)."""
    records = _read_split("query", split).to_dict("records")
    for r in records:
        for field in _JSON_FIELDS:
            if field in r:
                r[field] = _maybe_json(r[field])
    return records


@lru_cache(maxsize=None)
def get_beaver_schema(split: str) -> list[dict]:
    """Tabellen eines Splits: db, table_name, column_names, column_types, example_rows, ..."""
    return _read_split("table", split).to_dict("records")


def _fmt_example(v) -> str | None:
    if v is None or (isinstance(v, float) and v != v):  # None / NaN
        return None
    if isinstance(v, str):
        return "'" + v.replace("'", "''")[:40] + "'"
    return str(v)


CONSTRAINTS_FILE = BEAVER_DIR / "constraints.json"


@lru_cache(maxsize=None)
def _load_constraints() -> dict:
    """PK/FK aus data/beaver/constraints.json (einmalig erzeugt mit extract_beaver_constraints.py)."""
    if not CONSTRAINTS_FILE.exists():
        warnings.warn(f"{CONSTRAINTS_FILE} fehlt: DDL wird ohne PK/FK gebaut. "
                      "Einmalig `python -m src.data_loaders.extract_beaver_constraints` ausfuehren.")
        return {}
    return json.loads(CONSTRAINTS_FILE.read_text(encoding="utf-8"))


def _build_ddl(row: dict, n_examples: int = 3, pk: list = None, fks: list = None) -> str:
    """CREATE TABLE im Spider-Ent-Format. BEAVER (beaver-table) liefert weder DDL noch PK/FK, nur
    column_names, column_types und example_columns (pro Spalte eine Liste von Werten);
    PK/FK kommen aus constraints.json. Zusammengesetzte FKs werden wie in Spider-Ent pro
    Spaltenpaar als eigene Zeile geschrieben."""
    names = json.loads(row["column_names"])
    types = json.loads(row["column_types"])
    examples = json.loads(row["example_columns"]) if row.get("example_columns") else []
    tail = []
    if pk:
        tail.append(f"PRIMARY KEY ({', '.join(f'`{c}`' for c in pk)})")
    for fk in fks or []:
        for col, ref_col in zip(fk["columns"], fk["ref_columns"]):
            tail.append(f"FOREIGN KEY (`{col}`) REFERENCES `{fk['ref_table']}` (`{ref_col}`)")
    lines = []
    for i, (name, typ) in enumerate(zip(names, types)):
        vals = [s for s in map(_fmt_example, examples[i] if i < len(examples) else []) if s is not None]
        comment = f" /*Examples: {', '.join(dict.fromkeys(vals[:n_examples]))}*/" if vals else ""
        sep = "," if (i < len(names) - 1 or tail) else ""
        lines.append(f"`{name}` {typ}{comment}{sep}")
    lines += [t + ("," if i < len(tail) - 1 else "") for i, t in enumerate(tail)]
    return f"CREATE TABLE `{row['table_name']}` (\n" + "\n".join(lines) + "\n);"


@lru_cache(maxsize=None)
def get_beaver_schema_with_candidates(db: str) -> list[dict]:
    """Schema einer Datenbank (dw, nova, neutron) wie schema_with_parsed_candidates in
    spider_ent_data: [{"ddl": str, "candidates": {"table": str, "columns": [str]}}]."""
    constraints = _load_constraints().get(db, {})
    pks = constraints.get("primary_keys", {})
    fks = constraints.get("foreign_keys", {})
    rows = get_beaver_schema(db)
    # beaver-table schreibt Namen GROSS, die MySQL-Datenbanken klein (z.B. ADDRESS_SCOPES vs.
    # address_scopes): Constraints case-insensitiv zuordnen und auf die Schema-Schreibweise bringen.
    canon_table = {r["table_name"].lower(): r["table_name"] for r in rows}
    canon_col = {r["table_name"].lower(): {c.lower(): c for c in json.loads(r["column_names"])} for r in rows}

    def canon(table, cols):
        return [canon_col.get(table.lower(), {}).get(c.lower(), c) for c in cols]

    pks = {t.lower(): cols for t, cols in pks.items()}
    fks = {t.lower(): v for t, v in fks.items()}
    out = []
    for row in rows:
        name = row["table_name"]
        key = name.lower()
        pk = canon(key, pks[key]) if key in pks else None
        table_fks = [{"columns": canon(key, fk["columns"]),
                      "ref_table": canon_table.get(fk["ref_table"].lower(), fk["ref_table"]),
                      "ref_columns": canon(fk["ref_table"], fk["ref_columns"])}
                     for fk in fks.get(key, [])]
        ddl = _build_ddl(row, pk=pk, fks=table_fks)
        cands = parse_ddl(ddl)
        assert cands["columns"] == json.loads(row["column_names"]), name
        out.append({"ddl": ddl, "candidates": cands})
    return out


def get_beaver_gold_schema(question: dict) -> dict[str, list]:
    """Gold-Schema aus den menschlichen Annotationen: alle Tabellen aus `tables`, Spalten aus
    column_mapping und join_keys (jeweils 'TABELLE.SPALTE'). Schreibweise wie im Schema.
    Spalten, die im Schema nicht existieren, bleiben erhalten (Recall-Obergrenze, siehe
    get_beaver_data)."""
    schema = get_beaver_schema_with_candidates(question["db"])
    canon_table = {t["candidates"]["table"].lower(): t["candidates"]["table"] for t in schema}
    canon_col = {t["candidates"]["table"].lower(): {c.lower(): c for c in t["candidates"]["columns"]}
                 for t in schema}
    gold = {canon_table[t.lower()]: [] for t in question["tables"] if t.lower() in canon_table}

    refs = [x for cols in question["column_mapping"].values() for x in cols]
    refs += [x for pair in question["join_keys"] for x in pair]
    for ref in refs:
        table, _, col = ref.rpartition(".")
        table = canon_table.get(table.lower())
        if table is None:
            continue
        col = canon_col[table.lower()].get(col.lower(), col)
        if col not in gold.setdefault(table, []):
            gold[table].append(col)
    return gold


def get_beaver_data(split: str, tokenizer=None, max_tokens=None, max_items: int = None) -> list[dict]:
    """Wie get_spider_ent_data: Liste von {"input", "gold_schema", "sql", "question", "db", "db_schema"}.
    split: dw, nova, neutron oder dw_real. Jede Frage bekommt das komplette Schema ihrer DB."""
    schema = None
    shared_input = None
    items = []
    for q in get_beaver_questions(split):
        if schema is None:
            schema = get_beaver_schema_with_candidates(q["db"])
        if max_tokens is None:
            # ohne Kontextfenster haengt der Input nicht von der Frage ab -> einmal berechnen
            if shared_input is None:
                shared_input = create_schema_linker_input(schema, q["question"], None, q["db"], None, None, False, max_items)
            linker_input = shared_input
        else:
            linker_input = create_schema_linker_input(schema, q["question"], max_tokens, q["db"], tokenizer, None, False, max_items)
        items.append({"input": linker_input, "gold_schema": get_beaver_gold_schema(q), "sql": q["sql"],
                      "question": q["question"], "db": q["db"], "db_schema": schema, "id": q["id"]})
    return items


def get_beaver_db_dir() -> Path:
    """Ordner mit den entpackten Datenbanken (fuer Execution Accuracy)."""
    return BEAVER_DIR / "db"
