"""Zweistufiges Schema Linking mit drex-max (aus src/analysis/drex_max_test.ipynb).

  Stufe 1: kompaktes Schema (Tabellen, Spalten, FK-Ziele) -> ein Noul pro Tabelle
  Stufe 2: volle DDL nur der ausgewaehlten Tabellen       -> ein Noul pro Spalte

Voraussetzung: NACE_API_KEY in der Umgebung bzw. in .env.

Beispiele (aus dem Repo-Root):
  python -m src.linking.drex_two_stage --sample 30 --seed 42 --relation-aware \\
      --pack-items 40 --column-pack-items 150 --out spider_ent_drex_max_30
  python -m src.linking.drex_two_stage --table-threshold 0.3          # alle Fragen
  python -m src.linking.drex_two_stage --dataset beaver --split nova --sample 30 --out beaver_nova_30
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
from dotenv import load_dotenv

from src.utils import (_extract_fk_targets, create_schema_linker_input,
                       group_tables_by_fk_component)

load_dotenv()

RESULTS_DIR = Path(__file__).resolve().parents[1] / "analysis" / "results"

DREX_URL = "https://console.nace.ai/v1/systemone"
# Version fest angeben: der Alias "drex-max" zeigt auf die jeweils neueste Version (am 2026-12-01: drex-max-v1.2;
# aeltere Namen wie drex-max-v1.1 werden angenommen, aber als v1.2 beantwortet). Die tatsaechlich antwortende Version
# steht in jeder Response im Feld "model" und wird pro Frage in den Ergebnissen gespeichert ("models").
DREX_MODEL = "drex-max-v1.2"

RULES = ("A column counts as referenced if it appears in SELECT, WHERE, a JOIN condition, GROUP BY, "
         "HAVING, ORDER BY, or inside an aggregation function of the SQL query that answers the question. "
         "If a table is used only via * or COUNT(*) and no other column of it is referenced, "
         "its first column counts as referenced.")

TABLE_RULES = ("A table is needed if at least one of its columns is referenced in the SQL query that answers the question, "
               "or if it is needed to join other needed tables. "
               "The schema shown is only one part of a large database; the needed tables may be in another part.")

# Optionale Ergaenzung der TABLE_RULES (--join-hint): nicht jeder Join ist als FK deklariert (BEAVER dw: gar keiner).
# Standard ist AUS, damit der Baseline mit den Regeln aus Spider-Ent vergleichbar bleibt.
JOIN_HINT = (" Foreign keys are not always declared: the FK information shown may be incomplete, and tables can be "
             "joinable through columns with matching or similar names (for example PORT_ID or NETWORK_ID) even "
             "when no FK is shown.")

# httpx-Default-Timeout sind 5s; drex-max mit ~500 Fragen pro Request braucht deutlich laenger.
TIMEOUT = httpx.Timeout(600.0, connect=30.0)
MAX_RETRIES = 4


# --------------------------------------------------------------------------- API

def query_drex(state, questions):
    """Ein drex-max-Request. questions: {name: instruction}.
    Gibt ein Objekt mit .nouls[name].noul und .usage.input_tokens/.output_tokens zurueck
    (gleiche Form wie die Jev-SDK-Response, damit die Jev-Eval-Funktionen unveraendert laufen)."""
    payload = {
        "model": DREX_MODEL,
        "state": state,
        "questions": {name: {"type": "noul", "instructions": instr} for name, instr in questions.items()},
    }
    headers = {"Authorization": f"Bearer {os.environ['NACE_API_KEY']}"}
    # Retry mit exponentiellem Backoff bei Rate-Limit (429), Serverfehlern (5xx) und Netzfehlern -
    # bei parallelen Calls wahrscheinlicher als bei sequentiellen.
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = httpx.post(DREX_URL, headers=headers, json=payload, timeout=TIMEOUT)
            if response.status_code == 429 or response.status_code >= 500:
                raise httpx.HTTPStatusError(f"HTTP {response.status_code}", request=response.request, response=response)
            break
        except (httpx.TransportError, httpx.HTTPStatusError):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** attempt, 30) + random.random())
    response.raise_for_status()
    body = response.json()
    return SimpleNamespace(
        nouls={k: SimpleNamespace(noul=a["noul"]) for k, a in body["answers"].items()},
        usage=SimpleNamespace(input_tokens=body["usage"]["input_tokens"],
                              output_tokens=body["usage"]["output_tokens"]),
        models=[body.get("model")],
        request_ids=[body.get("request_id")],
        eval_ms=body.get("evaluation_time_ms") or 0.0,
    )


def merge_responses(responses):
    """Fuehrt die Responses aller Gruppen einer Frage zu einem Objekt mit .nouls und .usage zusammen."""
    return SimpleNamespace(
        nouls={k: a for resp in responses for k, a in resp.nouls.items()},
        usage=SimpleNamespace(
            input_tokens=sum(resp.usage.input_tokens for resp in responses),
            output_tokens=sum(resp.usage.output_tokens for resp in responses),
        ),
        models=sorted({m for resp in responses for m in getattr(resp, "models", [])}, key=str),
        request_ids=[i for resp in responses for i in getattr(resp, "request_ids", [])],
        eval_ms=sum(getattr(resp, "eval_ms", 0.0) for resp in responses),
    )


# ------------------------------------------------------------------- Chunking

def compact_table(t, canon=None):
    # 'tabelle(spalte1, spalte2) FK -> ziel1, ziel2' - ohne Typen, Backticks und Beispielwerte
    # canon: {kleingeschriebener Name: echter Tabellenname}. _extract_fk_targets liefert kleingeschriebene Namen;
    # damit die FK-Ziele in derselben Schreibweise wie die Tabellenzeilen stehen (BEAVER: GROSS), wird hier
    # die echte Schreibweise eingesetzt. Bei kleingeschriebenen Schemas (Spider-Ent) aendert sich nichts.
    line = f"{t['candidates']['table']}({', '.join(t['candidates']['columns'])})"
    fks = _extract_fk_targets(t['ddl'])
    if fks:
        canon = canon or {}
        line += f" FK -> {', '.join(canon.get(x, x) for x in sorted(fks))}"
    return line


def _group_into_table_chunks(tables, max_tables, relation_aware, pack_components=True, pack_items=None):
    # Liste von Tabellen-Listen mit hoechstens max_tables Tabellen.
    # relation_aware=False: Greedy in Originalreihenfolge (altes Verhalten).
    # relation_aware=True: ganze FK-Komponenten bleiben zusammen (bis max_tables); nur eine Komponente, die allein
    #   groesser als max_tables ist, wird der Reihe nach zerschnitten. Mehrere Komponenten werden nur bis
    #   pack_items (Standard: max_tables) zu einem Chunk zusammengelegt; pack_components=False: nie zusammenlegen.
    if not relation_aware:
        return [tables[i:i + max_tables] for i in range(0, len(tables), max_tables)]
    merge_limit = max_tables if pack_items is None else pack_items
    if not pack_components:
        merge_limit = 0
    chunks, pending = [], []

    def flush():
        chunks.extend(pending[i:i + max_tables] for i in range(0, len(pending), max_tables))

    for component in group_tables_by_fk_component(tables):
        if pending and len(pending) + len(component) <= merge_limit:
            pending = pending + component
            continue
        flush()
        pending = component
    flush()
    return chunks


def chunk_compact(tables, max_tables, relation_aware=False, pack_components=True, pack_items=None):
    canon = {t['candidates']['table'].lower(): t['candidates']['table'] for t in tables}
    return [[(t['candidates']['table'], compact_table(t, canon)) for t in group]
            for group in _group_into_table_chunks(tables, max_tables, relation_aware, pack_components, pack_items)]


def fk_neighbors(tables, selected):
    # Tabellen, die per FK direkt mit einer ausgewaehlten Tabelle verbunden sind (beide Richtungen)
    neighbors = set()
    for t in tables:
        name = t['candidates']['table'].lower()
        targets = {x.lower() for x in _extract_fk_targets(t['ddl'])}
        if name in selected:
            neighbors |= targets
        if targets & selected:
            neighbors.add(name)
    return neighbors - selected


# ------------------------------------------------------------------- Pipeline

def _ask(q, state, questions):
    # Ein Call; Fehler werden gemeldet und der Chunk uebersprungen (None).
    try:
        return query_drex(state=state, questions=questions)
    except Exception as e:
        print(f"Error processing question {q['question']} with db_id {q['db']}: {e}")
        return None


def _ask_all(q, jobs, max_workers=None):
    # Alle Calls einer Stufe gleichzeitig (Threads; httpx.post blockiert nur auf I/O).
    # jobs: Liste von (state, questions). Reihenfolge der Ergebnisse = Reihenfolge der jobs.
    # Gibt (Responses, Anzahl fehlgeschlagener Calls) zurueck.
    if not jobs:
        return [], 0
    with ThreadPoolExecutor(max_workers=max_workers or len(jobs)) as pool:
        futures = [pool.submit(_ask, q, state, questions) for state, questions in jobs]
        responses = [f.result() for f in futures]
    ok = [r for r in responses if r is not None]
    return ok, len(responses) - len(ok)


def question_key(q):
    """Eindeutiger Schluessel einer Frage fuer das Checkpoint (BEAVER: id, sonst db + Fragetext)."""
    return str(q.get("id") or f"{q['db']}::{q['question']}")


def dict_to_response(d):
    # Gegenstueck zu response_to_dict
    return SimpleNamespace(
        nouls={k: SimpleNamespace(noul=v) for k, v in d["nouls"].items()},
        usage=SimpleNamespace(**d["usage"]),
        # aeltere Checkpoints/Ergebnisse kennen diese Felder nicht
        models=d.get("models", []),
        request_ids=d.get("request_ids", []),
        eval_ms=d.get("eval_ms", 0.0),
    )


def _result_to_item(r):
    item = {**r, "response": response_to_dict(r["response"])}
    if "table_response" in r:
        item["table_response"] = response_to_dict(r["table_response"])
    return item


def _load_checkpoint(path, config):
    """Liest bereits fertige Fragen aus der JSONL-Datei. Bricht ab, wenn sie mit einer anderen
    Konfiguration entstanden ist (sonst wuerden Ergebnisse verschiedener Laeufe vermischt)."""
    done = {}
    if path is None or not Path(path).exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("config") != config:
                raise SystemExit(f"Checkpoint {path} stammt aus einem Lauf mit anderer Konfiguration.\n"
                                 f"  Checkpoint: {item.get('config')}\n  Jetzt:      {config}\n"
                                 "Anderen --out-Namen waehlen oder die .jsonl-Datei loeschen.")
            item["response"] = dict_to_response(item["response"])
            item["table_response"] = dict_to_response(item["table_response"])
            done[item["key"]] = item
    return done


def run_drex_two_stage(data, table_threshold=0.3, include_fk_neighbors=False, max_workers=None,
                       relation_aware=False, max_items=512, pack_components=True,
                       pack_items=None, column_pack_items=None, checkpoint=None, config=None,
                       table_rules=TABLE_RULES):
    """max_workers: maximale Zahl gleichzeitiger Calls pro Stufe und Frage (None = alle Chunks gleichzeitig).
    Stufe 2 haengt vom Ergebnis von Stufe 1 ab und startet erst danach.
    max_items: maximale Zahl Fragen pro Call (Stufe 1: Tabellen, Stufe 2: Spalten).
    relation_aware=True: zuerst FK-zusammenhaengende Tabellen zusammen chunken, innerhalb des max_items-Limits;
    False: bisheriges Greedy in Tabellenreihenfolge.
    pack_items / column_pack_items (Stufe 1: Tabellen, Stufe 2: Spalten): Obergrenze fuer Chunks, in denen MEHRERE
    FK-Gruppen zusammengelegt werden (Standard: max_items). Eine einzelne Gruppe darf bis max_items gross werden.
    pack_components=False (mit relation_aware): jede FK-Gruppe in einen eigenen Chunk, nie mehrere Gruppen
    zusammen - mehr kleine Calls, die parallel laufen. Gruppen > max_items werden trotzdem zerschnitten."""
    # checkpoint: JSONL-Datei, in die jede erfolgreich bearbeitete Frage sofort angehaengt wird. Existiert sie,
    # werden diese Fragen uebersprungen (Fortsetzen nach Abbruch). Fragen mit fehlgeschlagenen API-Calls werden
    # NICHT gespeichert und beim naechsten Start erneut versucht.
    done = _load_checkpoint(checkpoint, config)
    if done:
        print(f"Checkpoint: {len(done)} Fragen bereits fertig, Rest wird berechnet.")
    results = []
    n_failed_questions = 0
    for i, q in enumerate(data):
        key = question_key(q)
        if key in done:
            results.append(done[key])
            continue
        start_zeit = time.perf_counter()
        # Stufe 1: Tabellen - alle Chunks parallel
        table_jobs = [
            ({"question": q['question'], "schema": "\n".join(line for _, line in chunk), "rules": table_rules},
             {name: f"Is table {name} needed for the SQL query?" for name, _ in chunk})
            for chunk in chunk_compact(q['db_schema'], max_items, relation_aware, pack_components, pack_items)
        ]
        table_responses, failed_1 = _ask_all(q, table_jobs, max_workers)
        seconds_stage1 = time.perf_counter() - start_zeit
        table_scores = {k: a.noul for resp in table_responses for k, a in resp.nouls.items()}

        selected = {t.lower() for t, p in table_scores.items() if p >= table_threshold}
        if include_fk_neighbors:
            selected |= fk_neighbors(q['db_schema'], selected)
        selected_tables = [t for t in q['db_schema'] if t['candidates']['table'].lower() in selected]

        # Stufe 2: Spalten der ausgewaehlten Tabellen - alle Chunks parallel
        column_jobs = [
            ({"question": q['question'], "schema": chunk['ddl'], "rules": RULES},
             {c: f"Is column {c} referenced in the SQL query?" for c in chunk['candidate_strings']})
            for chunk in create_schema_linker_input(selected_tables, q['question'], None, q['db'], None, None,
                                                    relation_aware=relation_aware, max_items=max_items,
                                                    pack_components=pack_components, pack_items=column_pack_items)
        ]
        column_responses, failed_2 = _ask_all(q, column_jobs, max_workers)

        failed_calls = failed_1 + failed_2
        result = {"id": q.get("id"), "key": key,
                  "question": q['question'], "db_id": q['db'], "sql": q['sql'], "gold_schema": q['gold_schema'],
                  "table_scores": table_scores, "selected_tables": sorted(selected),
                  "table_response": merge_responses(table_responses),
                  "seconds": time.perf_counter() - start_zeit,
                  "seconds_stage1": seconds_stage1,
                  "seconds_stage2": time.perf_counter() - start_zeit - seconds_stage1,
                  "calls_stage1": len(table_jobs), "calls_stage2": len(column_jobs),
                  "failed_calls": failed_calls,
                  "response": merge_responses(column_responses)}
        results.append(result)
        if failed_calls:
            n_failed_questions += 1
        elif checkpoint is not None:
            Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.write(json.dumps({**_result_to_item(result), "config": config}) + "\n")
        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{len(data)}] fertig, {n_failed_questions} Fragen mit fehlgeschlagenen Calls", flush=True)
    versions = {}
    for r in results:
        for m in r["table_response"].models + r["response"].models:
            versions[m] = versions.get(m, 0) + 1
    print(f"Antwortende DREX-Version(en) (Anzahl Chunk-Responses): {versions or 'nicht gespeichert'}")
    if len(versions) > 1:
        print("WARNUNG: Der Lauf enthaelt Antworten MEHRERER Modellversionen - Ergebnisse nicht direkt vergleichbar.")
    if n_failed_questions:
        print(f"\nWARNUNG: {n_failed_questions} Fragen hatten fehlgeschlagene API-Calls und sind unvollstaendig "
              "(Scores fehlen). Sie sind nicht im Checkpoint: erneut starten, um sie nachzuholen.")
    return results


# ------------------------------------------------------------------ Evaluation

def response_to_dict(resp):
    return {
        "nouls": {k: a.noul for k, a in resp.nouls.items()},
        "usage": {"input_tokens": resp.usage.input_tokens,
                  "output_tokens": resp.usage.output_tokens},
        "models": list(getattr(resp, "models", [])),
        "request_ids": list(getattr(resp, "request_ids", [])),
        "eval_ms": getattr(resp, "eval_ms", 0.0),
    }


def save_results(results, file_name):
    """Schreibt results als JSON. Relative Namen landen in src/analysis/results/."""
    path = Path(file_name)
    if not path.is_absolute():
        path = RESULTS_DIR / path
    path = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = []
    for r in results:
        item = {**r, "response": response_to_dict(r["response"])}
        # Zusammengefuehrte Responses aus Stufe 1 (Tabellen)
        if "table_response" in r:
            item["table_response"] = response_to_dict(r["table_response"])
        serializable.append(item)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=4)
    return path


def _gold_cols(gold):
    return {(t.lower(), c.lower()) for t, cols in gold.items() for c in (cols or []) if t and c}


def _scores(response):
    # 'table.column' -> noul-Wahrscheinlichkeit
    return {tuple(k.lower().split(".", 1)): a.noul for k, a in response.nouls.items()}


def eval_results(results, threshold=0.5, beta=6):
    """Micro P/R/F-beta ueber (table, column)-Paare, identisch zu jev_test.ipynb / src/QLora/evaluate.py."""
    tp = n_pred = n_gold = 0
    perfect_recall = 0
    for r in results:
        gold = _gold_cols(r["gold_schema"])
        pred = {k for k, p in _scores(r["response"]).items() if p >= threshold}
        tp += len(pred & gold)
        n_pred += len(pred)
        n_gold += len(gold)
        perfect_recall += gold <= pred
    p = tp / n_pred if n_pred else 0.0
    rec = tp / n_gold if n_gold else 0.0
    b2 = beta ** 2
    f = (1 + b2) * p * rec / (b2 * p + rec) if (b2 * p + rec) else 0.0
    return {"threshold": threshold, "precision": p, "recall": rec, f"f{beta}": f,
            "perfect_recall_rate": perfect_recall / len(results),
            "avg_pred_cols": n_pred / len(results), "tp": tp, "pred": n_pred, "gold": n_gold}


def stage1_table_recall(results, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5)):
    # Recall auf Tabellenebene: Wie viele Gold-Tabellen haette Stufe 1 bei welcher Schwelle durchgelassen?
    print(f"{'thr':>5} {'R_tab':>7} {'R=1':>7} {'#tab':>7}")
    for thr in thresholds:
        hit = total = n_sel = all_found = 0
        for r in results:
            gold = {t.lower() for t in r['gold_schema'] if t}
            sel = {t.lower() for t, p in r['table_scores'].items() if p >= thr}
            hit += len(gold & sel)
            total += len(gold)
            n_sel += len(sel)
            all_found += gold <= sel
        print(f"{thr:>5.2f} {hit / total:>7.4f} {all_found / len(results):>7.4f} {n_sel / len(results):>7.2f}")


def present_results(results, max_misses=10):
    print(f"Fragen: {len(results)}")

    # Gold-Spalten, die gar nicht unter den Kandidaten sind
    missing = sum(len(_gold_cols(r["gold_schema"]) - set(_scores(r["response"]))) for r in results)
    print(f"Gold-Spalten ohne Kandidat: {missing}")

    usage_in = sum(r["response"].usage.input_tokens for r in results)
    usage_out = sum(r["response"].usage.output_tokens for r in results)
    print(f"Tokens: input={usage_in:,}  output={usage_out:,}\n")

    secs = np.array([r["seconds"] for r in results])
    print(f"Zeit gesamt: {secs.sum():.2f} s")
    print(f"Sekunden/Frage: Mittel = {secs.mean():.2f}, Median = {np.median(secs):.2f}, "
          f"p95 = {np.percentile(secs, 95):.2f}, max = {secs.max():.2f}\n")

    print(f"{'thr':>5} {'P':>7} {'R':>7} {'F6':>7} {'R=1':>7} {'#pred':>7}")
    for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        m = eval_results(results, thr)
        print(f"{thr:>5.2f} {m['precision']:>7.4f} {m['recall']:>7.4f} {m['f6']:>7.4f} "
              f"{m['perfect_recall_rate']:>7.4f} {m['avg_pred_cols']:>7.2f}")

    # Fehleranalyse bei 0.5: Fragen mit verpassten Gold-Spalten
    misses = []
    for r in results:
        s = _scores(r["response"])
        missed = {k: s.get(k) for k in _gold_cols(r["gold_schema"]) if s.get(k, 0) < 0.5}
        if missed:
            misses.append((r["question"], r["sql"], missed))
    print(f"\nFragen mit verpassten Gold-Spalten @0.5: {len(misses)}")
    for qtext, sql, missed in misses[:max_misses]:
        print(f"- {qtext}\n  {sql}\n  missed: {missed}")


# ------------------------------------------------------------------------ CLI

def _git_state():
    # Code-Stand des Laufs. dirty=True heisst: es gibt uncommittete Aenderungen, der Hash allein reicht nicht.
    import subprocess
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def write_run_meta(path, entry):
    """Haengt einen Lauf-Eintrag an <out>.meta.json an (ein Eintrag je Start, auch beim Fortsetzen)."""
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": []}
    meta["runs"].append(entry)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["spider_ent", "beaver"], default="spider_ent")
    ap.add_argument("--split", default="dw", help="nur BEAVER: dw, nova, neutron oder dw_real")
    ap.add_argument("--table-threshold", type=float, default=0.3, help="Schwelle fuer Stufe 1 (Tabellen)")
    ap.add_argument("--include-fk-neighbors", action="store_true")
    ap.add_argument("--join-hint", action="store_true",
                    help="TABLE_RULES um den Hinweis ergaenzen, dass nicht alle Joins als FK angegeben sind")
    ap.add_argument("--max-workers", type=int, default=None, help="max. parallele Calls pro Stufe und Frage")
    ap.add_argument("--relation-aware", action="store_true", help="FK-zusammenhaengende Tabellen gemeinsam chunken")
    ap.add_argument("--no-pack-components", action="store_true", help="jede FK-Gruppe in eigenen Chunk")
    ap.add_argument("--max-items", type=int, default=512, help="max. Fragen pro Call")
    ap.add_argument("--pack-items", type=int, default=None, help="Stufe 1: Obergrenze beim Zusammenlegen von Gruppen")
    ap.add_argument("--column-pack-items", type=int, default=None, help="Stufe 2: dito, in Spalten")
    ap.add_argument("--sample", type=int, default=None, help="zufaellige Stichprobe von N Fragen")
    ap.add_argument("--seed", type=int, default=42, help="Seed der Stichprobe (42 = wie im Jev-Test)")
    ap.add_argument("--out", type=str, default=None, help="Ergebnisdatei (relativ zu src/analysis/results/)")
    args = ap.parse_args()

    # Loader erst hier importieren: Spider-Ent liest beim Import mehrere JSON-Dateien.
    if args.dataset == "beaver":
        from src.data_loaders.beaver_data import get_beaver_data
        data = get_beaver_data(args.split, max_items=args.max_items)
    else:
        from src.data_loaders.spider_ent_data import get_spider_ent_data
        data = get_spider_ent_data(max_items=args.max_items)
    if args.sample:
        data = random.Random(args.seed).sample(data, args.sample)

    # Mit --out wird zusaetzlich <out>.jsonl als Checkpoint geschrieben; derselbe Aufruf setzt nach einem
    # Abbruch automatisch fort. Die Konfiguration schuetzt vor dem Vermischen verschiedener Laeufe.
    checkpoint = None
    if args.out:
        out_path = Path(args.out)
        checkpoint = (out_path if out_path.is_absolute() else RESULTS_DIR / out_path).with_suffix(".jsonl")
    # join_hint nur aufnehmen, wenn gesetzt: Checkpoints aelterer Laeufe (ohne dieses Feld) bleiben gueltig.
    config = {k: v for k, v in vars(args).items() if k not in ("out", "max_workers", "join_hint")}
    if args.join_hint:
        config["join_hint"] = True

    meta_path = checkpoint.with_suffix(".meta.json") if checkpoint else None
    run_entry = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "git": _git_state(), "config": config,
                 "drex_model_requested": DREX_MODEL, "n_questions": len(data), "max_workers": args.max_workers,
                 "table_rules": TABLE_RULES + (JOIN_HINT if args.join_hint else ""), "column_rules": RULES}
    wall_start = time.perf_counter()

    results = run_drex_two_stage(
        data,
        checkpoint=checkpoint,
        config=config,
        table_rules=TABLE_RULES + (JOIN_HINT if args.join_hint else ""),
        table_threshold=args.table_threshold,
        include_fk_neighbors=args.include_fk_neighbors,
        max_workers=args.max_workers,
        relation_aware=args.relation_aware,
        max_items=args.max_items,
        pack_components=not args.no_pack_components,
        pack_items=args.pack_items,
        column_pack_items=args.column_pack_items,
    )

    print("Stufe 1 (Tabellen):")
    stage1_table_recall(results)
    print(f"Tokens Stufe 1: input={sum(r['table_response'].usage.input_tokens for r in results):,}\n")

    # 'Gold-Spalten ohne Kandidat' zaehlt hier die Gold-Spalten, deren Tabelle in Stufe 1 rausgefallen ist
    print("Stufe 2 (Spalten):")
    present_results(results)

    if meta_path:
        done = [r for r in results if not r.get("failed_calls")]
        run_entry.update({
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "wall_seconds": round(time.perf_counter() - wall_start, 1),
            "questions_complete": len(done), "questions_with_failed_calls": len(results) - len(done),
            "tokens": {"stage1_input": sum(r["table_response"].usage.input_tokens for r in results),
                       "stage1_output": sum(r["table_response"].usage.output_tokens for r in results),
                       "stage2_input": sum(r["response"].usage.input_tokens for r in results),
                       "stage2_output": sum(r["response"].usage.output_tokens for r in results)},
            "answering_models": sorted({m for r in results for m in r["table_response"].models + r["response"].models}, key=str),
        })
        write_run_meta(meta_path, run_entry)
        print(f"Lauf-Metadaten: {meta_path}")
    if args.out:
        print(f"\nGespeichert: {save_results(results, args.out)}")


if __name__ == "__main__":
    main()
