#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pdf_cli.py — работа с pdf_processors из терминала, без админ-панели.

Команды:
  process  обработать PDF/папку → txt/json + наполнение txt-корпуса для обучения
  info     окружение, доступные движки, флаги типов файлов, настройки OCR
  stats    сколько строк в корпусе и в TokenStorage
  export   выгрузить корпус/токены в txt
  train    запустить finetune_tesseract.py (весь цикл дообучения)

Примеры:
  python pdf_cli.py process docs/ -r --out-dir results/cli --format both
  python pdf_cli.py process spec.cdw.pdf --stdout > spec.txt
  python pdf_cli.py process drawing.dwg.pdf --engine ocr --lang rus_gost --dpi 400
  cat a.pdf | python pdf_cli.py process - --name a.cdw.pdf --stdout
  python pdf_cli.py info
  python pdf_cli.py export --source corpus --out corpus.txt
  python pdf_cli.py train --samples-limit 3000 --fresh

Короткая форма (без слова process):
  python pdf_cli.py docs/ -r
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
COMMANDS = ("process", "info", "stats", "export", "train")
DEFAULT_CORPUS_TXT = "results/training_corpus.txt"


def eprint(*parts):
    print(*parts, file=sys.stderr, flush=True)


def load_env():
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def accepts_kw(func, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def sanitize_name(name: str) -> str:
    stem = re.sub(r"[^0-9A-Za-zА-Яа-яЁё._-]+", "_", str(name or "result"))
    return stem.strip("._") or "result"


def apply_env_overrides(args):
    """Переопределяем env ДО импорта pdf_processors/config_env."""
    mapping = {
        "lang": "OCR_LANG",
        "dpi": "OCR_DPI",
        "psm": "OCR_PSM",
        "tessdata": "TESSDATA_PREFIX",
        "results_dir": "RESULTS_DIR",
    }
    for attr, env_name in mapping.items():
        value = getattr(args, attr, None)
        if value not in (None, ""):
            os.environ[env_name] = str(value)
    if getattr(args, "save_images", False):
        os.environ["SAVE_IMAGES"] = "1"
    if getattr(args, "debug", False):
        os.environ["DEBUG"] = "1"
    corpus_txt = getattr(args, "corpus_txt", None)
    if corpus_txt:
        os.environ["TRAINING_CORPUS_TXT"] = str(corpus_txt)
    if getattr(args, "no_corpus", False):
        os.environ["TRAINING_CORPUS_ENABLED"] = "0"


# --------------------------------------------------------------------------------------
# Txt-корпус (fallback, если в pdf_processors нет TextCorpusStorage)
# --------------------------------------------------------------------------------------
class CorpusWriter:
    _CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b]")
    _SPACES = {"\xa0": " ", "\u2007": " ", "\u202f": " ", "\u2009": " ", "\t": " "}

    def __init__(self, txt_path=DEFAULT_CORPUS_TXT, min_len=3, max_len=300):
        self.txt_path = str(txt_path)
        self.min_len = int(min_len)
        self.max_len = int(max_len)
        self._lock = threading.Lock()
        self._seen = set()
        Path(self.txt_path).parent.mkdir(parents=True, exist_ok=True)
        if Path(self.txt_path).is_file():
            with open(self.txt_path, "r", encoding="utf-8", errors="replace") as handle:
                for raw in handle:
                    clean = self.normalize_line(raw)
                    if clean:
                        self._seen.add(clean)

    @classmethod
    def normalize_line(cls, value):
        text = str(value or "")
        for bad, good in cls._SPACES.items():
            text = text.replace(bad, good)
        return re.sub(r"\s{2,}", " ", cls._CTRL.sub("", text)).strip()

    def split_lines(self, text):
        raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        for line in raw.split("\n"):
            clean = self.normalize_line(line)
            if len(clean) >= self.min_len and any(ch.isalnum() for ch in clean):
                yield clean

    def store_lines(self, lines, source_name=""):
        added = []
        with self._lock:
            for line in lines:
                if self.max_len and len(line) > self.max_len:
                    continue
                if line in self._seen:
                    continue
                self._seen.add(line)
                added.append(line)
            if not added:
                return 0
            path = Path(self.txt_path)
            need_nl = path.is_file() and path.stat().st_size > 0
            if need_nl:
                with path.open("rb") as handle:
                    handle.seek(-1, os.SEEK_END)
                    need_nl = handle.read(1) not in (b"\n", b"\r")
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                if need_nl:
                    handle.write("\n")
                handle.write("\n".join(added) + "\n")
        return len(added)

    def store_text(self, text, source_name=""):
        return self.store_lines(self.split_lines(text), source_name)

    def get_lines(self):
        path = Path(self.txt_path)
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return [line.rstrip("\n") for line in handle if line.strip()]

    def count(self):
        return len(self.get_lines())


def build_corpus_writer(args):
    if getattr(args, "no_corpus", False):
        return None
    path = args.corpus_txt or os.getenv("TRAINING_CORPUS_TXT", DEFAULT_CORPUS_TXT)
    try:
        from pdf_processors import TextCorpusStorage
        kwargs = {}
        if accepts_kw(TextCorpusStorage.__init__, "min_len"):
            kwargs["min_len"] = args.min_len
        if accepts_kw(TextCorpusStorage.__init__, "max_len"):
            kwargs["max_len"] = args.max_len
        return TextCorpusStorage(path, **kwargs)
    except Exception:
        return CorpusWriter(path, args.min_len, args.max_len)


# --------------------------------------------------------------------------------------
# Ввод
# --------------------------------------------------------------------------------------
def iter_input_files(paths, patterns, recursive, limit):
    found = []
    for raw in paths:
        if raw == "-":
            found.append("-")
            continue
        path = Path(raw).expanduser()
        if path.is_file():
            found.append(str(path))
            continue
        if not path.is_dir():
            eprint(f"[WARN] нет пути: {path}")
            continue
        for pattern in patterns:
            walker = path.rglob(pattern) if recursive else path.glob(pattern)
            found.extend(str(p) for p in sorted(walker) if p.is_file())
    unique = list(dict.fromkeys(found))
    return unique[:limit] if limit > 0 else unique


def result_texts(result):
    texts = []
    for block in (result or {}).get("blocks") or []:
        text = block if isinstance(block, str) else (block or {}).get("text", "")
        text = str(text or "").strip()
        if text:
            texts.append(text)
    if not texts:
        full = str((result or {}).get("text") or "").strip()
        if full:
            texts = [full]
    return texts


def make_processor(name, args, token_storage, corpus_storage, delegated):
    from pdf_processors import PdfProcessingFactory, TextLayerPdfProcessor, OCRPdfProcessor

    if not args.force and not PdfProcessingFactory.is_processing_enabled(name):
        return None

    kwargs = {"token_storage": token_storage}
    if delegated and corpus_storage is not None:
        kwargs["corpus_storage"] = corpus_storage

    if args.engine == "text":
        return TextLayerPdfProcessor(**kwargs) if accepts_kw(TextLayerPdfProcessor.__init__, "token_storage") \
            else TextLayerPdfProcessor()
    if args.engine == "ocr":
        return OCRPdfProcessor(**kwargs)

    create_kwargs = {"token_storage": token_storage}
    if delegated and corpus_storage is not None and accepts_kw(PdfProcessingFactory.create, "corpus_storage"):
        create_kwargs["corpus_storage"] = corpus_storage
    return PdfProcessingFactory.create(name, **create_kwargs)


def write_outputs(out_dir, name, result, fmt, meta):
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_name(name)
    written = []
    if fmt in ("txt", "both"):
        path = out_dir / f"{stem}.txt"
        path.write_text("\n\n".join(result_texts(result)) + "\n", encoding="utf-8", newline="\n")
        written.append(str(path))
    if fmt in ("json", "both"):
        path = out_dir / f"{stem}.json"
        payload = dict(result or {})
        payload["_meta"] = meta
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        written.append(str(path))
    return written


# --------------------------------------------------------------------------------------
# Команды
# --------------------------------------------------------------------------------------
def cmd_process(args):
    files = iter_input_files(args.paths, args.pattern, args.recursive, args.limit)
    if not files:
        eprint("[FATAL] нет входных файлов")
        return 2
    eprint(f"файлов к обработке: {len(files)}")
    if args.dry_run:
        for item in files:
            eprint(f"  {item}")
        return 0

    try:
        from pdf_processors import PdfProcessingFactory, TokenStorage
    except Exception as exc:
        eprint(f"[FATAL] не удалось импортировать pdf_processors: {exc}")
        return 2

    token_storage = TokenStorage(args.db) if args.db else None
    corpus = build_corpus_writer(args)
    delegated = accepts_kw(PdfProcessingFactory.create, "corpus_storage")
    if corpus is not None:
        eprint(f"txt-корпус: {corpus.txt_path} ({'пишет процессор' if delegated else 'пишет CLI'})")
    if token_storage is not None:
        eprint(f"TokenStorage: {args.db}")

    ok = failed = skipped = empty = 0
    added_total = 0
    started = time.time()

    for item in files:
        is_stdin = item == "-"
        name = args.name or ("stdin.pdf" if is_stdin else Path(item).name)
        try:
            data = sys.stdin.buffer.read() if is_stdin else Path(item).read_bytes()
        except Exception as exc:
            eprint(f"[ERR] {name}: чтение не удалось: {exc}")
            failed += 1
            continue

        try:
            processor = make_processor(name, args, token_storage, corpus, delegated)
        except Exception as exc:
            eprint(f"[ERR] {name}: процессор не создан: {exc}")
            failed += 1
            if args.fail_fast:
                break
            continue

        if processor is None:
            eprint(f"[SKIP] {name}: тип отключён в env (--force чтобы обойти)")
            skipped += 1
            continue

        proc_name = type(processor).__name__
        t0 = time.time()
        try:
            result = processor.process(data, name)
        except Exception as exc:
            eprint(f"[ERR] {name} ({proc_name}): {exc}")
            failed += 1
            if args.fail_fast:
                break
            continue
        elapsed = round(time.time() - t0, 2)

        texts = result_texts(result)
        if not texts:
            empty += 1
        if corpus is not None and not delegated:
            added_total += corpus.store_text("\n".join(texts), name)

        meta = {"file": name, "processor": proc_name, "seconds": elapsed,
                "blocks": len(texts), "chars": sum(len(t) for t in texts)}
        if args.out_dir:
            for path in write_outputs(args.out_dir, name, result, args.format, meta):
                eprint(f"  → {path}")

        if not args.quiet:
            if args.format == "json":
                payload = dict(result or {})
                payload["_meta"] = meta
                print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
            else:
                print("\n\n".join(texts))
            sys.stdout.flush()

        ok += 1
        eprint(f"[OK] {name} ({proc_name}): блоков {len(texts)}, {elapsed} c")

    eprint("=" * 60)
    eprint(f"готово {ok}, ошибок {failed}, пропущено {skipped}, пустых {empty}, "
           f"{time.time() - started:.1f} c")
    if corpus is not None:
        try:
            eprint(f"txt-корпус: {corpus.txt_path} — всего строк {corpus.count()}"
                   + (f", добавлено {added_total}" if not delegated else ""))
        except Exception:
            pass
    return 1 if failed else 0


def cmd_info(args):
    import importlib.util

    print("=== pdf_cli / окружение ===")
    print(f"python      : {sys.version.split()[0]}")
    try:
        import pdf_processors
        print(f"модуль      : {pdf_processors.__file__}")
        has_corpus = hasattr(pdf_processors, "TextCorpusStorage")
        print(f"TextCorpusStorage в модуле: {'да' if has_corpus else 'нет (CLI пишет txt сам)'}")
    except Exception as exc:
        print(f"модуль      : импорт не удался: {exc}")

    print("\n--- зависимости ---")
    for module in ("fitz", "cv2", "numpy", "pytesseract", "pdf2image", "PIL"):
        print(f"{module:<12}: {'ok' if importlib.util.find_spec(module) else 'НЕТ'}")

    print("\n--- tesseract ---")
    binary = shutil.which("tesseract")
    print(f"binary      : {binary or 'НЕТ в PATH'}")
    if binary:
        env = os.environ.copy()
        if args.tessdata:
            env["TESSDATA_PREFIX"] = str(args.tessdata)
        try:
            version = subprocess.run([binary, "--version"], capture_output=True, text=True)
            print((version.stdout or version.stderr).splitlines()[0])
            langs = subprocess.run([binary, "--list-langs"], capture_output=True, text=True, env=env)
            print(f"TESSDATA_PREFIX={env.get('TESSDATA_PREFIX', '(не задан)')}")
            print("языки       : " + ", ".join((langs.stdout or langs.stderr).split()[1:]))
        except Exception as exc:
            print(f"проверка не удалась: {exc}")
    print(f"text2image  : {shutil.which('text2image') or 'НЕТ в PATH'}")

    print("\n--- флаги типов файлов ---")
    try:
        from pdf_processors import PdfProcessingFactory as factory
        for sample in ("test.dwg.pdf", "test.cdw.pdf", "test.pdf"):
            print(f"{sample:<14}: {'включён' if factory.is_processing_enabled(sample) else 'ОТКЛЮЧЁН'}")
        for getter in ("_allowed_file_types", "_disabled_file_types"):
            if hasattr(factory, getter):
                print(f"{getter[1:]:<20}: {sorted(getattr(factory, getter)()) or '—'}")
    except Exception as exc:
        print(f"не удалось прочитать флаги: {exc}")

    print("\n--- настройки OCR (config_env) ---")
    try:
        import config_env as cfg
        for key in ("OCR_LANG", "OCR_DPI", "OCR_PSM", "OCR_USE_ADVANCED_RECOGNITION",
                    "RESULTS_DIR", "SAVE_IMAGES", "IS_PRODUCTION"):
            print(f"{key:<30}: {getattr(cfg, key, '—')}")
    except Exception as exc:
        print(f"config_env недоступен: {exc}")

    print("\n--- корпус ---")
    corpus_path = args.corpus_txt or os.getenv("TRAINING_CORPUS_TXT", DEFAULT_CORPUS_TXT)
    path = Path(corpus_path)
    print(f"txt         : {path} {'(есть)' if path.is_file() else '(нет)'}")
    if path.is_file():
        lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        print(f"строк       : {len(lines)}, уникальных {len(set(lines))}")
    return 0


def cmd_stats(args):
    corpus_path = Path(args.corpus_txt or os.getenv("TRAINING_CORPUS_TXT", DEFAULT_CORPUS_TXT))
    print("=== txt-корпус ===")
    if corpus_path.is_file():
        lines = [line for line in corpus_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        print(f"файл        : {corpus_path}")
        print(f"строк       : {len(lines)} (уникальных {len(set(lines))})")
        print(f"размер      : {corpus_path.stat().st_size / 1024:.1f} КБ")
        if lines:
            lengths = sorted(len(line) for line in lines)
            print(f"длина строк : min {lengths[0]}, медиана {lengths[len(lengths) // 2]}, max {lengths[-1]}")
            print("примеры     :")
            for line in lines[:args.head]:
                print(f"  {line[:100]}")
    else:
        print(f"нет файла: {corpus_path}")

    db_path = Path(args.db or "results/unique_tokens.db")
    print("\n=== TokenStorage ===")
    if not db_path.is_file():
        print(f"нет БД: {db_path}")
        return 0
    conn = sqlite3.connect(str(db_path))
    try:
        tokens = conn.execute("SELECT COUNT(*) FROM unique_tokens").fetchone()[0]
        blocks = conn.execute("SELECT COUNT(*) FROM processed_blocks").fetchone()[0]
        print(f"файл        : {db_path}")
        print(f"уникальных строк: {tokens}, блоков: {blocks}")
        print("топ источников:")
        for source, count in conn.execute(
            "SELECT source_file, COUNT(*) c FROM unique_tokens GROUP BY source_file ORDER BY c DESC LIMIT ?",
            (args.head,),
        ):
            print(f"  {count:>6}  {source}")
    finally:
        conn.close()
    return 0


def cmd_export(args):
    if args.source == "db":
        db_path = Path(args.db or "results/unique_tokens.db")
        if not db_path.is_file():
            eprint(f"[FATAL] нет БД: {db_path}")
            return 2
        conn = sqlite3.connect(str(db_path))
        try:
            lines = [row[0] for row in conn.execute("SELECT token FROM unique_tokens ORDER BY token")]
        finally:
            conn.close()
    else:
        corpus_path = Path(args.corpus_txt or os.getenv("TRAINING_CORPUS_TXT", DEFAULT_CORPUS_TXT))
        if not corpus_path.is_file():
            eprint(f"[FATAL] нет корпуса: {corpus_path}")
            return 2
        lines = [line.strip() for line in corpus_path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()]

    lines = list(dict.fromkeys(lines))
    if args.max_len:
        lines = [line for line in lines if len(line) <= args.max_len]
    if args.limit > 0:
        lines = lines[: args.limit]

    payload = "\n".join(lines) + "\n"
    if args.out:
        path = Path(args.out).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8", newline="\n")
        eprint(f"выгружено {len(lines)} строк → {path}")
    else:
        sys.stdout.write(payload)
    return 0


def cmd_train(args):
    try:
        import finetune_tesseract
    except Exception as exc:
        eprint(f"[FATAL] finetune_tesseract недоступен: {exc}")
        return 2
    return finetune_tesseract.main(list(args.train_args or []))


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="pdf_processors из терминала (без админ-панели)",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus-txt", default=None, help="txt-корпус для обучения")
    common.add_argument("--db", default=None, help="TokenStorage sqlite (по умолчанию не трогаем)")
    common.add_argument("--tessdata", default=None, help="TESSDATA_PREFIX")
    common.add_argument("--lang", default=None, help="OCR_LANG, напр. rus_gost")
    common.add_argument("--dpi", type=int, default=None)
    common.add_argument("--psm", type=int, default=None)
    common.add_argument("--results-dir", default=None)
    common.add_argument("--save-images", action="store_true")
    common.add_argument("--debug", action="store_true")

    proc = sub.add_parser("process", parents=[common], help="обработать PDF/папку",
                          formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    proc.add_argument("paths", nargs="+", help="файлы, каталоги или '-' для stdin")
    proc.add_argument("--name", default=None, help="имя файла для stdin (определяет процессор)")
    proc.add_argument("-r", "--recursive", action="store_true")
    proc.add_argument("--pattern", action="append", default=["*.pdf"])
    proc.add_argument("--limit", type=int, default=0)
    proc.add_argument("--engine", choices=("auto", "text", "ocr"), default="auto")
    proc.add_argument("--force", action="store_true", help="игнорировать ALLOWED/DISABLED_FILE_TYPES")
    proc.add_argument("--out-dir", default=None, help="куда писать результаты")
    proc.add_argument("--format", choices=("txt", "json", "both"), default="txt")
    proc.add_argument("--no-corpus", action="store_true", help="не писать txt-корпус")
    proc.add_argument("--min-len", type=int, default=3)
    proc.add_argument("--max-len", type=int, default=300)
    proc.add_argument("--quiet", action="store_true", help="не печатать текст в stdout")
    proc.add_argument("--fail-fast", action="store_true")
    proc.add_argument("--dry-run", action="store_true")
    proc.set_defaults(func=cmd_process)

    info = sub.add_parser("info", parents=[common], help="окружение и настройки")
    info.set_defaults(func=cmd_info, corpus_txt=None, no_corpus=False, min_len=3, max_len=300)

    stats = sub.add_parser("stats", parents=[common], help="статистика корпуса и БД")
    stats.add_argument("--head", type=int, default=5)
    stats.set_defaults(func=cmd_stats, no_corpus=False, min_len=3, max_len=300)

    export = sub.add_parser("export", parents=[common], help="выгрузить строки в txt")
    export.add_argument("--source", choices=("corpus", "db"), default="corpus")
    export.add_argument("--out", default=None, help="файл (по умолчанию stdout)")
    export.add_argument("--limit", type=int, default=0)
    export.add_argument("--max-len", type=int, default=0)
    export.set_defaults(func=cmd_export, no_corpus=False, min_len=3)

    train = sub.add_parser("train", help="запустить finetune_tesseract.py")
    train.add_argument("train_args", nargs=argparse.REMAINDER)
    train.set_defaults(func=cmd_train)
    return parser


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv.insert(0, "process")
    args = build_parser().parse_args(argv)
    load_env()
    apply_env_overrides(args)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        eprint("\n[INTERRUPTED]")
        return 130


if __name__ == "__main__":
    sys.exit(main())