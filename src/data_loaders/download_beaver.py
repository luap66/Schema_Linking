"""Laedt BEAVER (beaverbench/beaver-table + beaver-query) nach data/beaver/.

Voraussetzungen (beide Repos sind gated):
  1. Auf https://huggingface.co/datasets/beaverbench/beaver-table und
     .../beaver-query die Nutzungsbedingungen akzeptieren.
  2. Einloggen:  hf auth login   (oder HF_TOKEN setzen)

Aufruf:  python -m src.data_loaders.download_beaver [--no-db]

Die Revisions sind gepinnt, damit die Ergebnisse reproduzierbar bleiben.
"""
import argparse
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

BEAVER_DIR = Path(__file__).resolve().parents[2] / "data" / "beaver"

REPOS = {
    "table": ("beaverbench/beaver-table", "86f2c4ec45990ac30677dfdfec9826f28171000a"),
    "query": ("beaverbench/beaver-query", "3c8eb607ee2b7709ad4b1d53243e04af1b9eda4b"),
}


def download(include_db: bool = True) -> None:
    for name, (repo_id, revision) in REPOS.items():
        ignore = None if (include_db or name != "table") else ["beaver_db.zip"]
        path = snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision,
            local_dir=BEAVER_DIR / name,
            ignore_patterns=ignore,
        )
        print(f"{repo_id} @ {revision[:8]} -> {path}")

    db_zip = BEAVER_DIR / "table" / "beaver_db.zip"
    db_dir = BEAVER_DIR / "db"
    if include_db and db_zip.exists() and not db_dir.exists():
        print(f"Entpacke {db_zip.name} -> {db_dir}")
        with zipfile.ZipFile(db_zip) as zf:
            zf.extractall(db_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-db", action="store_true", help="beaver_db.zip (260 MB) nicht laden")
    download(include_db=not ap.parse_args().no_db)
