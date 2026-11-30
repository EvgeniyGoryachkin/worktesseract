#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
corpus_export.py — выгрузка НОВЫХ строк из TokenStorage в txt-корпус для дообучения.

В unique_tokens добавляются колонки:
    exported_at   TEXT     — когда строка ушла в обучение (NULL = ещё не уходила)
    export_batch  TEXT     — идентификатор выгрузки (для отката)
    export_count  INTEGER  — сколько раз выгружалась

Режимы:
    pending  (по умолчанию) только непомеченные строки + пометка после записи
    append   все строки, дедуп по содержимому файла (старое поведение)
    replace  перезаписать корпус из БД (backup обязателен)

Терминал:
    python corpus_export.py --stats
    python corpus_export.py --mode pending --dry-run
    python corpus_export.py --mode pending
    python corpus_export.py --archive-clear --batch 20261118_030000
    python corpus_export.py --reset-batch 20261118_030000
    python corpus_export.py --reset-all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS = "results/training_corpus.txt"
DEFAULT_DB = "results/unique_tokens.db"
FILTERED_SUFFIX = "#filtered"

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b]")
_SPACES = {"\xa0": " ", "\u2007": " ", "\u202f": " ", "\u2009": " ", "\t": " "}
_OCR_SOURCE_RE = re.compile(r"\.dwg(?:\.pdf)?$", re.IGNORECASE)

EXPORT_COLUMNS = (
    ("exported_at", "TEXT"),
    ("export_batch", "TEXT"),
    ("export_count", "INTEGER NOT NULL DEFAULT 0"),
)


def _load_env():
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    path = BASE_DIR / ".env"
    if path.exists():
        load_dotenv(path, override=False)


def resolve_path(value) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()


def get_db_path(db_path=None) -> Path:
    _load_env()
    return resolve_path(db_path or os.getenv("TOKEN_DB_PATH") or os.getenv("TOKENS_DB_PATH") or DEFAULT_DB)


def get_corpus_path(corpus_path=None) -> Path:
    _load_env()
    return resolve_path(corpus_path or os.getenv("TRAINING_CORPUS_TXT") or DEFAULT_CORPUS)


def normalize_line(value) -> str:
    text = str(value or "")
    for bad, good in _SPACES.items():
        text = text.replace(bad, good)
    return re.sub(r"\s{2,}", " ", _CTRL.sub("", text)).strip()


def read_corpus_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [normalize_line(line) for line in
            path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]


# --------------------------------------------------------------------------------------
# Схема
# --------------------------------------------------------------------------------------
def _table_exists(conn, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def ensure_export_schema(conn) -> bool:
    if not _table_exists(conn, "unique_tokens"):
        return False
    existing = {row[1] for row in conn.execute("PRAGMA table_info(unique_tokens)")}
    for name, ddl in EXPORT_COLUMNS:
        if name not in existing:
            conn.execute(f"ALTER TABLE unique_tokens ADD COLUMN {name} {ddl}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_unique_tokens_exported_at ON unique_tokens(exported_at)")
    conn.commit()
    return True


def _connect(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    ensure_export_schema(conn)
    return conn


# --------------------------------------------------------------------------------------
# Чтение / пометка / сброс
# --------------------------------------------------------------------------------------
def fetch_db_tokens(db_path: Path, exclude_ocr=True, min_len=3, max_len=300, only_pending=False):
    filters = {"db_rows": 0, "skipped_ocr": 0, "skipped_short": 0, "skipped_long": 0, "skipped_junk": 0}
    pairs, filtered_raw = [], []
    if not db_path.is_file():
        return pairs, filtered_raw, filters

    conn = _connect(db_path)
    try:
        query = "SELECT token, source_file FROM unique_tokens"
        if only_pending:
            query += " WHERE exported_at IS NULL"
        query += " ORDER BY token"
        rows = conn.execute(query).fetchall()
    finally:
        conn.close()

    for row in rows:
        filters["db_rows"] += 1
        raw = str(row["token"] or "")
        source = str(row["source_file"] or "")
        if exclude_ocr and _OCR_SOURCE_RE.search(source):
            filters["skipped_ocr"] += 1
            filtered_raw.append(raw)
            continue
        line = normalize_line(raw)
        if len(line) < min_len:
            filters["skipped_short"] += 1
            filtered_raw.append(raw)
            continue
        if not any(ch.isalnum() for ch in line):
            filters["skipped_junk"] += 1
            filtered_raw.append(raw)
            continue
        if max_len and len(line) > max_len:
            filters["skipped_long"] += 1
            filtered_raw.append(raw)
            continue
        pairs.append((raw, line))
    return pairs, filtered_raw, filters


def mark_exported(db_path: Path, tokens: list[str], batch: str) -> int:
    tokens = [token for token in dict.fromkeys(tokens) if token]
    if not tokens or not db_path.is_file():
        return 0
    now = datetime.now().isoformat(timespec="seconds")
    conn = _connect(db_path)
    try:
        with conn:
            conn.executemany(
                """
                UPDATE unique_tokens
                SET exported_at = ?, export_batch = ?, export_count = COALESCE(export_count, 0) + 1
                WHERE token = ?
                """,
                [(now, batch, token) for token in tokens],
            )
    finally:
        conn.close()
    return len(tokens)


def reset_export(db_path=None, batch=None, only_filtered=False) -> int:
    db = get_db_path(db_path)
    if not db.is_file():
        return 0
    conn = _connect(db)
    try:
        query = "UPDATE unique_tokens SET exported_at = NULL, export_batch = NULL WHERE exported_at IS NOT NULL"
        params: list = []
        if batch:
            query += " AND export_batch = ?"
            params.append(batch)
        elif only_filtered:
            query += " AND export_batch LIKE ?"
            params.append(f"%{FILTERED_SUFFIX}")
        with conn:
            cursor = conn.execute(query, params)
            changed = cursor.rowcount
    finally:
        conn.close()
    return max(0, int(changed or 0))


def export_stats(db_path=None) -> dict:
    db = get_db_path(db_path)
    info = {"db": str(db), "exists": db.is_file(), "total": 0, "pending": 0,
            "exported": 0, "filtered": 0, "last_batch": None, "last_export_at": None, "batches": []}
    if not db.is_file():
        return info
    conn = _connect(db)
    try:
        row = conn.execute("""
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN exported_at IS NULL THEN 1 ELSE 0 END) AS pending,
                   SUM(CASE WHEN exported_at IS NOT NULL THEN 1 ELSE 0 END) AS exported,
                   SUM(CASE WHEN export_batch LIKE '%#filtered' THEN 1 ELSE 0 END) AS filtered,
                   MAX(exported_at) AS last_export_at
            FROM unique_tokens
        """).fetchone()
        for key in ("total", "pending", "exported", "filtered"):
            info[key] = int(row[key] or 0)
        info["last_export_at"] = row["last_export_at"]
        batches = conn.execute("""
            SELECT export_batch, COUNT(*) AS c, MAX(exported_at) AS at
            FROM unique_tokens WHERE export_batch IS NOT NULL
            GROUP BY export_batch ORDER BY at DESC LIMIT 10
        """).fetchall()
        info["batches"] = [dict(item) for item in batches]
        info["last_batch"] = batches[0]["export_batch"] if batches else None
    finally:
        conn.close()
    return info


def corpus_stats(corpus_path=None) -> dict:
    path = get_corpus_path(corpus_path)
    lines = read_corpus_lines(path)
    return {
        "path": str(path),
        "exists": path.is_file(),
        "lines": len(lines),
        "unique": len(set(lines)),
        "size_kb": round(path.stat().st_size / 1024, 1) if path.is_file() else 0,
        "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
        if path.is_file() else None,
    }


# --------------------------------------------------------------------------------------
# Выгрузка
# --------------------------------------------------------------------------------------
def _write_meta(corpus: Path, lines: list[str], batch: str):
    meta = corpus.with_suffix(".sources.jsonl")
    now = datetime.now().isoformat(timespec="seconds")
    with meta.open("a", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(json.dumps({"line": line, "batch": batch, "at": now}, ensure_ascii=False) + "\n")


def export_tokens_to_corpus(db_path=None, corpus_path=None, mode="pending", exclude_ocr=True,
                            min_len=3, max_len=300, meta=True, dry_run=False,
                            mark=None, batch=None, limit=0) -> dict:
    if mode not in {"pending", "append", "replace"}:
        raise ValueError(f"неизвестный режим: {mode}")
    db = get_db_path(db_path)
    corpus = get_corpus_path(corpus_path)
    batch = batch or datetime.now().strftime("%Y%m%d_%H%M%S")
    mark = (mode == "pending") if mark is None else bool(mark)

    pairs, filtered_raw, filters = fetch_db_tokens(
        db, exclude_ocr=exclude_ocr, min_len=min_len, max_len=max_len,
        only_pending=(mode == "pending"),
    )

    line_to_raws: dict[str, list[str]] = {}
    for raw, line in pairs:
        line_to_raws.setdefault(line, []).append(raw)
    candidates = list(line_to_raws)
    if limit > 0:
        candidates = candidates[:limit]

    existing = read_corpus_lines(corpus) if mode != "replace" else []
    existing_set = set(existing)
    added = [line for line in candidates if line not in existing_set]

    info = {
        "db": str(db), "corpus": str(corpus), "mode": mode, "batch": batch, "mark": mark,
        "db_rows": filters["db_rows"], "candidates": len(candidates),
        "added": len(added), "duplicates": len(candidates) - len(added),
        "total_before": len(existing),
        "total_after": len(candidates) if mode == "replace" else len(existing) + len(added),
        "filters": filters, "filtered_marked": len(filtered_raw),
        "marked": 0, "dry_run": dry_run, "backup": None,
        "at": datetime.now().isoformat(timespec="seconds"),
    }

    if dry_run:
        return info
    if mode == "replace" and not candidates:
        info["warning"] = "в БД нет подходящих строк — корпус не тронут"
        return info

    written: list[str] = []
    if mode == "replace":
        corpus.parent.mkdir(parents=True, exist_ok=True)
        if corpus.is_file():
            backup = corpus.with_name(f"{corpus.name}.{batch}.bak")
            shutil.copy2(corpus, backup)
            info["backup"] = str(backup)
        corpus.write_text("\n".join(candidates) + "\n", encoding="utf-8", newline="\n")
        written = candidates
    elif added:
        corpus.parent.mkdir(parents=True, exist_ok=True)
        need_nl = corpus.is_file() and corpus.stat().st_size > 0
        if need_nl:
            with corpus.open("rb") as handle:
                handle.seek(-1, os.SEEK_END)
                need_nl = handle.read(1) not in (b"\n", b"\r")
        with corpus.open("a", encoding="utf-8", newline="\n") as handle:
            if need_nl:
                handle.write("\n")
            handle.write("\n".join(added) + "\n")
        written = added

    if written and meta:
        try:
            _write_meta(corpus, written, batch)
        except Exception:
            pass

    if mark:
        # помечаем всё, что теперь лежит в корпусе, плюс отфильтрованное —
        # чтобы мусор не висел в "ожидают выгрузки" вечно
        raws = [raw for line in candidates for raw in line_to_raws[line]]
        info["marked"] = mark_exported(db, raws, batch)
        if filtered_raw:
            mark_exported(db, filtered_raw, f"{batch}{FILTERED_SUFFIX}")
        info["pending_after"] = export_stats(db)["pending"]
    return info


def archive_and_clear(corpus_path=None, batch=None) -> dict:
    """Вызывать ТОЛЬКО после успешного обучения: строки уже в rus.training_text."""
    corpus = get_corpus_path(corpus_path)
    batch = batch or datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {"corpus": str(corpus), "archive": None, "lines": 0, "cleared": False}
    if not corpus.is_file() or corpus.stat().st_size == 0:
        return result
    lines = read_corpus_lines(corpus)
    archive_dir = corpus.parent / "corpus_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / f"{corpus.stem}_{batch}{corpus.suffix}"
    shutil.copy2(corpus, archive)
    corpus.write_text("", encoding="utf-8")
    result.update(archive=str(archive), lines=len(lines), cleared=True)

    meta = corpus.with_suffix(".sources.jsonl")
    if meta.is_file() and meta.stat().st_size > 0:
        shutil.copy2(meta, archive_dir / f"{corpus.stem}_{batch}.sources.jsonl")
        meta.write_text("", encoding="utf-8")
    return result


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Выгрузка unique_tokens → txt-корпус с пометкой строк")
    parser.add_argument("--db", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--mode", choices=("pending", "append", "replace"), default="pending")
    parser.add_argument("--batch", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-ocr", action="store_true")
    parser.add_argument("--no-mark", action="store_true", help="не ставить exported_at")
    parser.add_argument("--min-len", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=300)
    parser.add_argument("--no-meta", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stats", action="store_true", help="статистика корпуса и меток")
    parser.add_argument("--pending", action="store_true", help="показать непомеченные строки")
    parser.add_argument("--archive-clear", action="store_true", help="архивировать и очистить корпус")
    parser.add_argument("--reset-batch", default=None)
    parser.add_argument("--reset-all", action="store_true")
    parser.add_argument("--reset-filtered", action="store_true")
    args = parser.parse_args()

    if args.stats:
        print(json.dumps({"corpus": corpus_stats(args.out), "export": export_stats(args.db)},
                         ensure_ascii=False, indent=2))
        return 0
    if args.pending:
        pairs, _, _ = fetch_db_tokens(get_db_path(args.db), not args.include_ocr,
                                      args.min_len, args.max_len, only_pending=True)
        for _, line in pairs:
            print(line)
        return 0
    if args.reset_batch or args.reset_all or args.reset_filtered:
        count = reset_export(args.db, batch=args.reset_batch, only_filtered=args.reset_filtered)
        print(json.dumps({"reset": count, "batch": args.reset_batch}, ensure_ascii=False))
        return 0
    if args.archive_clear:
        print(json.dumps(archive_and_clear(args.out, args.batch), ensure_ascii=False, indent=2))
        return 0

    info = export_tokens_to_corpus(
        db_path=args.db, corpus_path=args.out, mode=args.mode, batch=args.batch,
        exclude_ocr=not args.include_ocr, min_len=args.min_len, max_len=args.max_len,
        meta=not args.no_meta, dry_run=args.dry_run,
        mark=False if args.no_mark else None, limit=args.limit,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())