"""Liest PK/FK der BEAVER-Datenbanken aus einem laufenden MySQL-Server und speichert sie in
data/beaver/constraints.json. Einmalig ausfuehren; beaver_data.py liest danach nur noch die Datei.

Voraussetzung: die Dumps (data/beaver/db/beaver_db/*.sql) sind in MySQL importiert.
Zugang ueber Umgebung bzw. .env: MYSQL_HOST (localhost), MYSQL_PORT (3306), MYSQL_USER (root),
MYSQL_PASSWORD (leer).

Aufruf:  python -m src.data_loaders.extract_beaver_constraints [--dbs dw nova neutron]
"""
import argparse
import json
import os
from pathlib import Path

import pymysql
from dotenv import load_dotenv

load_dotenv()

OUT_FILE = Path(__file__).resolve().parents[2] / "data" / "beaver" / "constraints.json"

PK_SQL = """
SELECT TABLE_NAME, COLUMN_NAME
FROM information_schema.KEY_COLUMN_USAGE
WHERE TABLE_SCHEMA = %s AND CONSTRAINT_NAME = 'PRIMARY'
ORDER BY TABLE_NAME, ORDINAL_POSITION
"""

FK_SQL = """
SELECT CONSTRAINT_NAME, TABLE_NAME, COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
FROM information_schema.KEY_COLUMN_USAGE
WHERE TABLE_SCHEMA = %s AND REFERENCED_TABLE_NAME IS NOT NULL
ORDER BY TABLE_NAME, CONSTRAINT_NAME, ORDINAL_POSITION
"""


def extract(conn, db: str) -> dict:
    """{"primary_keys": {tabelle: [spalten]},
        "foreign_keys": {tabelle: [{"columns": [...], "ref_table": str, "ref_columns": [...]}]}}"""
    pks: dict[str, list] = {}
    fks: dict[str, dict] = {}
    with conn.cursor() as cur:
        cur.execute(PK_SQL, (db,))
        for table, col in cur.fetchall():
            pks.setdefault(table, []).append(col)
        cur.execute(FK_SQL, (db,))
        for name, table, col, ref_table, ref_col in cur.fetchall():
            fk = fks.setdefault(table, {}).setdefault(
                name, {"columns": [], "ref_table": ref_table, "ref_columns": []})
            fk["columns"].append(col)
            fk["ref_columns"].append(ref_col)
    return {"primary_keys": pks,
            "foreign_keys": {t: list(by_name.values()) for t, by_name in fks.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbs", nargs="+", default=["dw", "nova", "neutron"])
    args = ap.parse_args()

    conn = pymysql.connect(
        host=os.environ.get("MYSQL_HOST", "localhost"),
        port=int(os.environ.get("MYSQL_PORT", "3306")),
        user=os.environ.get("MYSQL_USER", "root"),
        password=os.environ.get("MYSQL_PASSWORD", ""),
    )
    with conn.cursor() as cur:
        cur.execute("SHOW DATABASES")
        available = {r[0] for r in cur.fetchall()}
    missing = [d for d in args.dbs if d not in available]
    if missing:
        raise SystemExit(f"Datenbanken nicht in MySQL gefunden: {missing}. Vorhanden: {sorted(available)}")

    out = {db: extract(conn, db) for db in args.dbs}
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for db, c in out.items():
        n_fk = sum(len(v) for v in c["foreign_keys"].values())
        print(f"{db}: {len(c['primary_keys'])} Tabellen mit PK, {n_fk} FK-Constraints")
    print(f"Gespeichert: {OUT_FILE}")


if __name__ == "__main__":
    main()
