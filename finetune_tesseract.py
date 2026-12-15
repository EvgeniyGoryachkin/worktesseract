#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
finetune_tesseract.py — дообучение Tesseract на txt-корпусе, который пишет pdf_processors.

Источник по умолчанию: results/training_corpus.txt (TextCorpusStorage).

Этапы:
  collect  — txt-корпус → дедуп → дописка в sub_modules/langdata_lstm/rus/rus.training_text (с backup)
  clean    — очистка sub_modules/tesstrain/data/rus_gost-ground-truth (*.box, *.tif, *.gt.txt, *.lstmf)
  split    — tresh/split_training_text.py (text2image → .tif / .box / .gt.txt)
  train    — make training MODEL_NAME=rus_gost START_MODEL=rus TESSDATA=... MAX_ITERATIONS=10000
  install  — data/rus_gost.traineddata → sub_modules/tesseract/tessdata/rus_gost.traineddata

Примеры:
  python finetune_tesseract.py --stop-after split --samples-limit 50
  python finetune_tesseract.py --samples-limit 3000 --fresh
  python finetune_tesseract.py --corpus-txt results/training_corpus.txt --results-dir results/txt
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None

try:
    from logger import logger
except Exception:  # pragma: no cover
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("finetune_tesseract")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "rus_gost"
DEFAULT_START_MODEL = "rus_gost"
DEFAULT_CORPUS_TXT = "results/training_corpus.txt"
DEFAULT_DB = "results/unique_tokens.db"
STAGES = ("collect", "clean", "split", "train", "install")
ROOT_NAMES = ("teach_tesseract_dev", "teach_tesseract-dev", "teach_tesseract")

GT_CLEAN_PATTERNS = ("*.box", "*.tif", "*.tiff", "*.png", "*.gt.txt", "*.lstmf")
CACHE_CLEAN_PATTERNS = ("all-lstmf*", "all-train*", "all-eval*", "*.lstmf")

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b]")
_SPACES = {"\xa0": " ", "\u2007": " ", "\u202f": " ", "\u2009": " ", "\t": " "}

_ARGPARSE_FLAG_RE = re.compile(r"""add_argument\(\s*["'](--[A-Za-z0-9][A-Za-z0-9_-]*)["']""")

_PAGE_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<page>\d+)$")


def _tail_index(base: str):
    match = re.search(r"_(\d+)$", base)
    return int(match.group(1)) if match else None


def normalize_gt_names(gt_dir: Path, dry_run: bool = False) -> list[tuple[str, str]]:
    """Приводим имена к схеме tesstrain: <base>.tif + <base>.box + <base>.gt.txt."""
    renamed: list[tuple[str, str]] = []

    def rename(src: Path, dst: Path):
        if dst.exists():
            logger.warning("пропускаю %s → %s: цель уже есть", src.name, dst.name)
            return
        renamed.append((src.name, dst.name))
        if not dry_run:
            src.rename(dst)

    gt_bases = {p.name[: -len(".gt.txt")] for p in gt_dir.glob("*.gt.txt")}

    # 1) text2image дописывает номер страницы: <base>_0.tif → <base>.tif (max_pages=1)
    for ext in (".tif", ".tiff", ".box"):
        for path in sorted(gt_dir.glob(f"*{ext}")):
            stem = path.name[: -len(ext)]
            if stem in gt_bases:
                continue
            match = _PAGE_SUFFIX_RE.match(stem)
            if match and match.group("base") in gt_bases:
                rename(path, gt_dir / f"{match.group('base')}{ext}")

    # 2) legacy: gt.txt назван по stem корпуса, картинки — по счётчику генератора
    boxes = {p.stem for p in gt_dir.glob("*.box")}
    gt_bases = {p.name[: -len(".gt.txt")] for p in gt_dir.glob("*.gt.txt")}
    if boxes and gt_bases and not (boxes & gt_bases) and len(boxes) == len(gt_bases):
        box_by_index = {_tail_index(b): b for b in boxes}
        gt_by_index = {_tail_index(g): g for g in gt_bases}
        if None not in box_by_index and None not in gt_by_index and set(box_by_index) == set(gt_by_index):
            logger.warning("gt.txt названы иначе, чем tif/box — выравниваю по индексу сэмпла")
            for index, gt_base in sorted(gt_by_index.items()):
                rename(gt_dir / f"{gt_base}.gt.txt", gt_dir / f"{box_by_index[index]}.gt.txt")
    return renamed

def script_cli_flags(script: Path) -> set[str]:
    """Только флаги, реально объявленные через add_argument, а не любые подстроки."""
    try:
        source = script.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return set()
    return set(_ARGPARSE_FLAG_RE.findall(source))

def ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, "")).strip() or default)
    except ValueError:
        return default


def load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if load_dotenv is not None and env_path.exists():
        load_dotenv(env_path, override=False)


# --------------------------------------------------------------------------------------
# Нормализация
# --------------------------------------------------------------------------------------
def normalize_line(value) -> str:
    text = str(value or "")
    for bad, good in _SPACES.items():
        text = text.replace(bad, good)
    text = _CTRL.sub("", text)
    return re.sub(r" {2,}", " ", text).strip()


def is_useful(line: str, min_len: int) -> bool:
    return len(line) >= min_len and any(ch.isalnum() for ch in line)


def wrap_line(line: str, max_len: int) -> list[str]:
    if max_len <= 0 or len(line) <= max_len:
        return [line]
    out: list[str] = []
    current = ""
    for word in line.split(" "):
        if len(word) > max_len:
            if current:
                out.append(current)
                current = ""
            out.extend(word[i:i + max_len] for i in range(0, len(word), max_len))
            continue
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_len:
            current += " " + word
        else:
            out.append(current)
            current = word
    if current:
        out.append(current)
    return out


# --------------------------------------------------------------------------------------
# Алфавит модели
# --------------------------------------------------------------------------------------
# `lstmtraining --stop_training` не умеет конвертировать алфавит: если обучающие
# строки содержат символы вне базовой модели, он падает с «Code range changed…»
# и не создаёт сеть (на выходе остаётся proto-model ~12 КБ без компонента lstm).
# Поэтому в обучение пускаем только символы из базового unicharset.
MIN_MODEL_BYTES = 1_000_000


def load_unicharset_chars(path) -> set[str]:
    """Символы из .unicharset (первая строка — их количество)."""
    if not path:
        return set()
    path = Path(path)
    if not path.is_file():
        return set()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        size = int(lines[0].strip())
    except (IndexError, ValueError):
        return set()
    chars = set()
    for line in lines[1:size + 1]:
        parts = line.split()
        if parts:
            chars.add(parts[0])
    return chars


def filter_text_lines(lines, charset, keep_space=True):
    """Оставляет строки, все символы которых есть в алфавите модели.

    Возвращает (kept, dropped, bad_chars). Символы вне алфавита в обучение не
    попадают: иначе charset меняется и --stop_training не может сохранить модель.
    """
    allowed = set(charset or ())
    if keep_space:
        allowed.add(" ")
    kept, dropped, bad = [], 0, set()
    for line in lines or []:
        extra = set(str(line)) - allowed
        if extra:
            dropped += 1
            bad |= extra
            continue
        kept.append(line)
    return kept, dropped, bad


def allowed_chars(cfg) -> set[str]:
    """Алфавит обучения: базовый unicharset модели + дополнительные символы.

    Доп. символы (например, I V X для римских цифр) задаются
    FINETUNE_EXTRA_CHARS / --extra-chars: они попадут в my.unicharset, и
    merge_unicharsets расширит алфавит модели (125 → 128), а обучение с
    --old_traineddata сконвертирует сеть.
    """
    chars = load_unicharset_chars(getattr(cfg, "unicharset", None))
    extra = str(getattr(cfg, "extra_chars", "") or "")
    return chars | {ch for ch in extra if not ch.isspace()}


def traineddata_components(path) -> set[str]:
    """Компоненты контейнера .traineddata (через combine_tessdata -d)."""
    tool = shutil.which("combine_tessdata")
    path = Path(path) if path else None
    if not tool or path is None or not path.is_file():
        return set()
    try:
        result = subprocess.run([tool, "-d", str(path)], capture_output=True,
                                text=True, timeout=120)
    except Exception:
        return set()
    names = set()
    listing = (result.stdout or "") + (result.stderr or "")
    for line in listing.splitlines():
        match = re.match(r"^\s*\d+:([A-Za-z0-9_-]+):", line)
        if match:
            names.add(match.group(1))
    return names


def has_lstm_network(path) -> bool:
    """Есть ли в .traineddata сама сеть (а не только unicharset/recoder)."""
    path = Path(path) if path else None
    if path is None or not path.is_file() or path.stat().st_size < MIN_MODEL_BYTES:
        return False
    if not shutil.which("combine_tessdata"):
        return True          # утилиты нет — доверяем размеру
    return "lstm" in traineddata_components(path)


# --------------------------------------------------------------------------------------
# Источники текста
# --------------------------------------------------------------------------------------
def txt_lines(path: Path):
    if not path.is_file():
        logger.warning("нет txt-корпуса: %s", path)
        return
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.strip():
                yield line


def iter_result_lines(obj):
    if obj is None:
        return
    if isinstance(obj, str):
        for line in obj.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            yield line
        return
    if isinstance(obj, dict):
        for key in ("text", "blocks", "blocks_data", "results", "files", "data"):
            if key in obj:
                yield from iter_result_lines(obj[key])
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            yield from iter_result_lines(item)


def results_dir_lines(directory: Path):
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".txt"}:
            continue
        if path.name.endswith(".sources.jsonl"):
            continue
        try:
            if path.suffix.lower() == ".json":
                yield from iter_result_lines(json.loads(path.read_text(encoding="utf-8", errors="replace")))
            else:
                yield from path.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception as exc:
            logger.warning("пропускаю %s: %s", path.name, exc)


def db_lines(db_path: Path):
    if not db_path.is_file():
        logger.warning("нет БД токенов: %s", db_path)
        return
    try:
        from pdf_processors import TokenStorage
        yield from TokenStorage(str(db_path)).get_unique_tokens()
        return
    except Exception as exc:
        logger.warning("TokenStorage недоступен (%s) — читаю sqlite напрямую", exc)
    conn = sqlite3.connect(str(db_path))
    try:
        for (token,) in conn.execute("SELECT token FROM unique_tokens ORDER BY token"):
            yield token
    finally:
        conn.close()


def feed_result(result: dict, source_name: str = "", txt_path: str = DEFAULT_CORPUS_TXT) -> int:
    """
    Хук, если процессор создавался с corpus_storage=None и корпус отключён:
        feed_result(processor.process(pdf_bytes, name), name)
    """
    lines = [normalize_line(line) for line in iter_result_lines(result)]
    lines = [line for line in lines if line]
    if not lines:
        return 0
    try:
        from pdf_processors import TextCorpusStorage
        return TextCorpusStorage(txt_path).store_lines(lines, source_name)
    except Exception as exc:
        logger.warning("TextCorpusStorage недоступен (%s) — пишу в txt напрямую", exc)
        path = Path(txt_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")
        return len(lines)


# --------------------------------------------------------------------------------------
# Конфигурация
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    teach_root: Path
    training_text: Path
    unicharset: Path | None
    tesstrain_dir: Path
    tessdata_dir: Path
    gt_dir: Path
    output_dir: Path
    split_script: Path | None
    fonts_conf: Path
    model_name: str
    start_model: str
    max_iterations: int
    log_dir: Path
    run_ts: str
    extra_chars: str = ""

    def as_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in self.__dict__.items()}


def find_teach_root(cli_value: str | None) -> Path:
    candidates: list[Path] = []
    if cli_value:
        candidates.append(Path(cli_value))
    if env_str("TEACH_TESSERACT_ROOT"):
        candidates.append(Path(os.environ["TEACH_TESSERACT_ROOT"]))
    for base in [PROJECT_ROOT, *PROJECT_ROOT.parents, Path("/")]:
        candidates.extend(base / name for name in ROOT_NAMES)
    for candidate in candidates:
        candidate = Path(candidate).expanduser()
        if (candidate / "sub_modules").is_dir() or (candidate / "tresh").is_dir():
            return candidate.resolve()
    raise SystemExit("[FATAL] Не найден teach_tesseract_dev. Укажи --teach-root /path/to/teach_tesseract_dev")


def find_split_script(teach_root: Path, cli_value: str | None) -> Path | None:
    if cli_value:
        path = Path(cli_value).expanduser()
        if not path.is_file():
            raise SystemExit(f"[FATAL] split-скрипт не найден: {path}")
        return path.resolve()
    for candidate in (
        teach_root / "tresh" / "split_training_text.py",
        teach_root / "tresh" / "split_training_text_pillow.py",
        teach_root / "split_training_text.py",
        teach_root / "sub_modules" / "tesstrain" / "split_training_text.py",
        teach_root / "sub_modules" / "langdata_lstm" / "split_training_text.py",
        PROJECT_ROOT / "split_training_text.py",
    ):
        if candidate.is_file():
            return candidate.resolve()
    hits = sorted(teach_root.rglob("split_training_text*.py"))
    return hits[0].resolve() if hits else None


def build_config(args) -> Config:
    teach_root = find_teach_root(args.teach_root)
    sub = teach_root / "sub_modules"
    model_name = args.model_name

    # Сначала канонический langdata-файл без .txt — его читает split_training_text.py
    if args.training_text:
        training_text = Path(args.training_text).expanduser()
    else:
        lang_dir = sub / "langdata_lstm" / args.lang
        variants = [lang_dir / f"{args.lang}.training_text", lang_dir / f"{args.lang}.training_text.txt"]
        existing = [path for path in variants if path.is_file()]
        if len(existing) == 2:
            logger.warning("Есть и %s, и .txt — беру %s (его читает генератор)", variants[0].name, variants[0].name)
        training_text = existing[0] if existing else variants[0]
    training_text = training_text.resolve()

    unicharset = training_text.parent / f"{args.lang}.unicharset"
    unicharset = unicharset.resolve() if unicharset.is_file() else None

    tesstrain = sub / "tesstrain"
    gt_dir = Path(args.gt_dir).expanduser() if args.gt_dir else tesstrain / "data" / f"{model_name}-ground-truth"
    fonts_conf = Path(args.fonts_conf or (Path.home() / "ocr_project" / "minimal_fonts.conf")).expanduser()

    return Config(
        teach_root=teach_root,
        training_text=training_text,
        unicharset=unicharset,
        tesstrain_dir=tesstrain.resolve(),
        tessdata_dir=(sub / "tesseract" / "tessdata").resolve(),
        gt_dir=gt_dir.resolve(),
        output_dir=(tesstrain / "data" / model_name).resolve(),
        split_script=find_split_script(teach_root, args.split_script),
        fonts_conf=fonts_conf.resolve(),
        model_name=model_name,
        start_model=args.start_model,
        max_iterations=args.max_iterations,
        log_dir=Path(args.log_dir).expanduser().resolve(),
        run_ts=ts(),
        extra_chars=str(args.extra_chars or ""),
    )


def preflight(cfg: Config, active: list[str], args) -> tuple[list[str], list[str]]:
    problems: list[str] = []
    warnings: list[str] = []

    if not cfg.training_text.is_file():
        problems.append(f"нет корпуса langdata: {cfg.training_text}")
    if not cfg.tesstrain_dir.is_dir():
        problems.append(f"нет tesstrain: {cfg.tesstrain_dir}")
    elif not (cfg.tesstrain_dir / "Makefile").is_file():
        problems.append(f"в {cfg.tesstrain_dir} нет Makefile")

    if "collect" in active:
        has_source = bool(args.results_dir or args.text_file or args.from_db)
        if not args.no_txt and not Path(args.corpus_txt).expanduser().is_file() and not has_source:
            warnings.append(f"txt-корпус не найден: {args.corpus_txt} — прогони приложение через pdf_processors")

    if "split" in active:
        if cfg.split_script is None:
            problems.append("не найден tresh/split_training_text.py — укажи --split-script")
        if cfg.unicharset is None:
            problems.append(f"нет rus.unicharset рядом с корпусом: {cfg.training_text.parent}")
        if not cfg.fonts_conf.is_file():
            problems.append(f"нет FONTCONFIG_FILE: {cfg.fonts_conf} (--fonts-conf)")
        if shutil.which("text2image") is None:
            problems.append("в PATH нет text2image")

    if "train" in active:
        start_file = cfg.tessdata_dir / f"{cfg.start_model}.traineddata"
        if not start_file.is_file():
            problems.append(f"нет START_MODEL '{cfg.start_model}': {start_file}")
        if shutil.which("make") is None:
            problems.append("в PATH нет make (обучение запускай в Linux/WSL)")
        for tool in ("tesseract", "lstmtraining", "combine_tessdata"):
            if shutil.which(tool) is None:
                warnings.append(f"в PATH нет {tool}")
        if (cfg.output_dir / "checkpoints").is_dir() and not args.fresh:
            warnings.append(f"есть чекпойнт {cfg.output_dir / 'checkpoints'} — make продолжит с него; для старта заново --fresh")
    return problems, warnings


# --------------------------------------------------------------------------------------
# ЭТАП 1: collect
# --------------------------------------------------------------------------------------
def stage_collect(cfg: Config, args) -> dict:
    raw_lines: list[str] = []
    sources: list[str] = []

    if not args.no_txt:
        path = Path(args.corpus_txt).expanduser()
        got = list(txt_lines(path))
        raw_lines.extend(got)
        sources.append(f"txt:{path}")
        logger.info("TXT-корпус %s: %d строк", path, len(got))

    if args.from_db:
        path = Path(args.db_path).expanduser()
        got = list(db_lines(path))
        raw_lines.extend(got)
        sources.append(f"db:{path}")
        logger.info("TokenStorage: %d строк", len(got))

    for name in args.results_dir or []:
        directory = Path(name).expanduser()
        if not directory.is_dir():
            logger.warning("нет каталога результатов: %s", directory)
            continue
        got = list(results_dir_lines(directory))
        raw_lines.extend(got)
        sources.append(f"results:{directory}")
        logger.info("RESULTS %s: %d строк", directory, len(got))

    for name in args.text_file or []:
        path = Path(name).expanduser()
        if not path.is_file():
            logger.warning("нет файла: %s", path)
            continue
        raw_lines.extend(path.read_text(encoding="utf-8", errors="replace").splitlines())
        sources.append(str(path))

    if not raw_lines:
        logger.warning("Новых строк нет — обучаем на текущем корпусе langdata")
        return {"added": 0, "sources": sources}

    prepared: list[str] = []
    for raw in raw_lines:
        line = normalize_line(raw)
        if not is_useful(line, args.min_len):
            continue
        prepared.extend(wrap_line(line, args.max_len))
    prepared = list(dict.fromkeys(prepared))

    charset = allowed_chars(cfg)
    dropped_chars: set[str] = set()
    dropped_lines = 0
    if charset and not getattr(args, "no_charset_filter", False):
        prepared, dropped_lines, dropped_chars = filter_text_lines(prepared, charset)
        if dropped_lines:
            logger.warning(
                "Отброшено %d строк: символы вне алфавита модели (%s). "
                "Смена алфавита ломает --stop_training.",
                dropped_lines, " ".join(sorted(dropped_chars))[:120])

    original = cfg.training_text.read_text(encoding="utf-8", errors="replace") if cfg.training_text.is_file() else ""
    existing = {normalize_line(line) for line in original.splitlines()}
    added = [line for line in prepared if args.no_dedupe or line not in existing]
    if args.limit > 0:
        added = added[: args.limit]
    if args.repeat > 1:
        added = [line for line in added for _ in range(args.repeat)]

    if not added:
        logger.info("Все %d строк уже есть в корпусе — дописывать нечего", len(prepared))
        return {"added": 0, "candidates": len(prepared), "sources": sources}

    new_chars = sorted(set("".join(added)) - set(original) - set(" \n"))
    if new_chars:
        logger.warning("Новые символы в корпусе: %s", " ".join(new_chars))

    backup_path = None
    if cfg.training_text.is_file():
        backup_dir = cfg.training_text.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f"{cfg.training_text.name}.{cfg.run_ts}.bak"
        if not args.dry_run:
            shutil.copy2(cfg.training_text, backup_path)
        logger.info("Backup корпуса → %s", backup_path)

    if not args.dry_run:
        cfg.training_text.parent.mkdir(parents=True, exist_ok=True)
        with cfg.training_text.open("a", encoding="utf-8", newline="\n") as handle:
            if original and not original.endswith("\n"):
                handle.write("\n")
            handle.write("\n".join(added) + "\n")
        (cfg.log_dir / f"appended_{cfg.run_ts}.txt").write_text("\n".join(added) + "\n", encoding="utf-8")

    logger.info("Дописано строк: %d (кандидатов %d, дедуп=%s)", len(added), len(prepared), not args.no_dedupe)
    return {"added": len(added), "candidates": len(prepared), "sources": sources,
            "new_chars": new_chars, "backup": str(backup_path) if backup_path else None,
            "charset_dropped_lines": dropped_lines,
            "charset_dropped_chars": "".join(sorted(dropped_chars))}


# --------------------------------------------------------------------------------------
# ЭТАП 2: clean
# --------------------------------------------------------------------------------------
def remove_files(directory: Path, patterns, dry_run: bool, backup_dir: Path | None = None) -> int:
    if not directory.is_dir():
        return 0
    removed = 0
    for pattern in patterns:
        for path in sorted(directory.glob(pattern)):
            if not path.is_file():
                continue
            removed += 1
            if dry_run:
                logger.info("[dry-run] удалил бы %s", path.name)
                continue
            if backup_dir is not None:
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(backup_dir / path.name))
            else:
                path.unlink()
    return removed


def stage_clean(cfg: Config, args) -> dict:
    cfg.gt_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = cfg.gt_dir.parent / f".gt_backup_{cfg.run_ts}" if args.gt_backup else None

    removed_gt = remove_files(cfg.gt_dir, GT_CLEAN_PATTERNS, args.dry_run, backup_dir)
    logger.info("ground-truth: удалено %d файлов (%s)", removed_gt, ", ".join(GT_CLEAN_PATTERNS))

    removed_cache = remove_files(cfg.output_dir, CACHE_CLEAN_PATTERNS, args.dry_run)
    logger.info("кеш списков обучения: удалено %d файлов", removed_cache)

    fresh = False
    if args.fresh and cfg.output_dir.is_dir():
        logger.warning("--fresh: удаляю чекпойнты %s", cfg.output_dir)
        if not args.dry_run:
            shutil.rmtree(cfg.output_dir, ignore_errors=True)
        fresh = True

    return {"removed_gt": removed_gt, "removed_cache": removed_cache, "fresh": fresh,
            "gt_backup": str(backup_dir) if backup_dir else None}


# --------------------------------------------------------------------------------------
# Запуск внешних команд
# --------------------------------------------------------------------------------------
def run_streamed(cmd: list[str], cwd: Path, env: dict, log_path: Path, dry_run: bool) -> int:
    pretty = " ".join(shlex.quote(str(part)) for part in cmd)
    logger.info("CMD: %s   (cwd=%s)", pretty, cwd)
    if dry_run:
        return 0

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {pretty}\n# cwd={cwd}\n")
        log.flush()
        proc = subprocess.Popen(
            [str(part) for part in cmd], cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
            start_new_session=(os.name == "posix"),
        )
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                text = decoder.decode(chunk)
                sys.stdout.write(text)
                sys.stdout.flush()
                log.write(text)
                log.flush()
            return proc.wait()
        except KeyboardInterrupt:
            logger.warning("Прерывание: останавливаю %s", cmd[0])
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            raise


def base_env(cfg: Config) -> dict:
    env = os.environ.copy()
    env["TESSDATA_PREFIX"] = str(cfg.tessdata_dir)
    env["PYTHONIOENCODING"] = "utf-8"
    env["MODEL_NAME"] = cfg.model_name
    env["START_MODEL"] = cfg.start_model
    env["TRAINING_TEXT"] = str(cfg.training_text)
    env["GROUND_TRUTH_DIR"] = str(cfg.gt_dir)
    env["MAX_ITERATIONS"] = str(cfg.max_iterations)
    env["FONTCONFIG_FILE"] = str(cfg.fonts_conf)
    env.pop("FONTCONFIG_PATH", None)
    return env


# --------------------------------------------------------------------------------------
# ЭТАП 3: split_training_text.py
# --------------------------------------------------------------------------------------
def stage_split(cfg: Config, args) -> dict:
    if cfg.split_script is None:
        raise RuntimeError("split_training_text.py не найден (--split-script)")

    flags = script_cli_flags(cfg.split_script)
    if flags:
        default_cwd = cfg.split_script.parent
    else:
        #_legacy-генератор с хардкодом: относительные пути считаются от корня проекта
        default_cwd = cfg.teach_root
        logger.warning(
            "Генератор %s без argparse — пути зашиты внутри кода. "
            "Запускаю из корня %s, аргументы не передаю.", cfg.split_script.name, default_cwd)

    cwd = Path(args.split_cwd).expanduser().resolve() if args.split_cwd else default_cwd
    started = time.time()

    # Готовим текст для генератора: корпус + доп. txt-файлы (--text-file),
    # только символы разрешённого алфавита (базовый unicharset + --extra-chars).
    text_files = [Path(name).expanduser() for name in (getattr(args, "text_file", None) or [])]
    source_txt = Path(args.corpus_txt).expanduser()
    if not source_txt.is_file() and not text_files:
        logger.warning("нет txt-корпуса %s — беру langdata %s", source_txt, cfg.training_text)
        source_txt = cfg.training_text
    split_text = source_txt
    charset = allowed_chars(cfg)
    if charset and not getattr(args, "no_charset_filter", False):
        raw_lines: list[str] = []
        if source_txt.is_file():
            raw_lines.extend(source_txt.read_text(encoding="utf-8", errors="replace").splitlines())
        for path in text_files:
            if not path.is_file():
                logger.warning("нет файла: %s", path)
                continue
            raw_lines.extend(path.read_text(encoding="utf-8", errors="replace").splitlines())
            logger.info("Доп. текст для split: %s", path)
        raw_lines = list(dict.fromkeys(line for line in raw_lines if line.strip()))
        kept, dropped, bad = filter_text_lines(raw_lines, charset)
        cfg.log_dir.mkdir(parents=True, exist_ok=True)
        split_text = cfg.log_dir / f"split_text_{cfg.run_ts}.txt"
        nl = chr(10)
        split_text.write_text(nl.join(kept) + (nl if kept else ""), encoding="utf-8")
        logger.info("Текст для split: %d из %d строк (отброшено %d, символы: %s)",
                    len(kept), len(raw_lines), dropped,
                    " ".join(sorted(bad))[:120] or "—")

    cmd = [sys.executable, str(cfg.split_script)]
    auto = {
        "--training-text": str(split_text),
        "--output-dir": str(cfg.gt_dir),
        "--model-name": cfg.model_name,
        "--unicharset": str(cfg.unicharset) if cfg.unicharset else None,
        "--fonts-conf": str(cfg.fonts_conf),
        "--font": args.font_name or None,
        "--limit": str(args.samples_limit),
        "--max-len": str(args.split_max_len) if args.split_max_len else None,
    }
    for flag, value in auto.items():
        if value and flag in flags:
            cmd += [flag, str(value)]
    ignored = [flag for flag, value in auto.items() if value and flag not in flags]
    if ignored:
        logger.warning("генератор не принимает %s — значения берутся из его кода", ", ".join(ignored))
    cmd += list(args.split_arg or [])

    code = run_streamed(cmd, cwd, base_env(cfg), cfg.log_dir / f"split_{cfg.run_ts}.log", args.dry_run)
    if code != 0:
        raise RuntimeError(f"split_training_text.py вернул код {code}")
    if args.dry_run:
        return {"returncode": 0}
    renamed = normalize_gt_names(cfg.gt_dir, args.dry_run)
    if renamed:
        logger.info("переименовано файлов: %d (%s → %s, ...)",
                    len(renamed), renamed[0][0], renamed[0][1])

    boxes = {p.stem for p in cfg.gt_dir.glob("*.box")}
    tifs = {p.stem for p in cfg.gt_dir.glob("*.tif")}
    gts = {p.name[: -len(".gt.txt")] for p in cfg.gt_dir.glob("*.gt.txt")}
    pairs = tifs & boxes & gts
    logger.info("ground-truth: box=%d tif=%d gt.txt=%d полных троек=%d",
                len(boxes), len(tifs), len(gts), len(pairs))

    if not pairs:
        logger.error("примеры имён — box: %s", sorted(boxes)[:3])
        logger.error("примеры имён — tif: %s", sorted(tifs)[:3])
        logger.error("примеры имён — gt : %s", sorted(gts)[:3])
        raise RuntimeError(f"В {cfg.gt_dir} нет троек tif+box+gt.txt с одинаковым именем — обучение нельзя")
    orphans = (tifs | boxes | gts) - pairs
    if orphans:
        logger.warning("файлов без пары: %d (например %s)", len(orphans), sorted(orphans)[:3])
    fresh_files = [p for p in cfg.gt_dir.iterdir() if p.is_file() and p.stat().st_mtime >= started - 2]
    if not fresh_files:
        raise RuntimeError(f"генератор не создал новых файлов в {cfg.gt_dir} — проверь пути внутри скрипта")
    if len(pairs) < 20:
        logger.warning("Мало сэмплов (%d) — дообучение будет неустойчивым", len(pairs))
    return {"returncode": code, "boxes": len(boxes), "tifs": len(tifs), "gt_txt": len(gts),
            "pairs": len(pairs), "orphans": len(orphans), "new_files": len(fresh_files)}


# --------------------------------------------------------------------------------------
# ЭТАП 4: make training
# --------------------------------------------------------------------------------------
def check_gt_charset(cfg: Config, args) -> None:
    """Страховка перед make: в GT не должно быть символов вне алфавита модели.

    Иначе merge_unicharsets расширит unicharset и `--stop_training` упадёт с
    «Code range changed» — на выходе снова proto-shell вместо модели.
    """
    if getattr(args, "no_charset_filter", False):
        return
    charset = allowed_chars(cfg)
    if not charset or not cfg.gt_dir.is_dir():
        return
    bad_files = 0
    bad_chars: set[str] = set()
    for gt in cfg.gt_dir.glob("*.gt.txt"):
        extra = set(gt.read_text(encoding="utf-8", errors="replace")) - charset
        extra -= {" ", chr(10), chr(13), chr(9)}
        if extra:
            bad_files += 1
            bad_chars |= extra
            if bad_files >= 25:      #_хватит для диагностики, не тормозим на тысячах файлов
                break
    if not bad_files:
        return
    message = (f"в ground-truth не менее {bad_files} файлов с символами вне алфавита модели "
               f"({''.join(sorted(bad_chars))[:80]}): merge_unicharsets расширит алфавит "
               f"и --stop_training не сохранит модель. Перегенерируй GT (этапы clean и split) "
               f"или запусти с --no-charset-filter, если обучаешь свой алфавит.")
    if getattr(args, "dry_run", False):
        logger.warning("[dry-run] %s", message)
        return
    raise RuntimeError(message)


def stage_train(cfg: Config, args) -> dict:
    check_gt_charset(cfg, args)
    try:
        tessdata_arg = os.path.relpath(cfg.tessdata_dir, cfg.tesstrain_dir)
    except ValueError:
        tessdata_arg = str(cfg.tessdata_dir)

    cmd = [
        "make", args.make_target,
        f"MODEL_NAME={cfg.model_name}",
        f"START_MODEL={cfg.start_model}",
        f"TESSDATA={tessdata_arg}",
        f"MAX_ITERATIONS={cfg.max_iterations}",
        f"GROUND_TRUTH_DIR={cfg.gt_dir}",
    ]
    if args.epochs:
        cmd.append(f"EPOCHS={args.epochs}")
    cmd.extend(args.make_var or [])

    started = time.time()
    code = run_streamed(cmd, cfg.tesstrain_dir, base_env(cfg),
                        cfg.log_dir / f"train_{cfg.run_ts}.log", args.dry_run)
    if code != 0:
        raise RuntimeError(f"make training вернул код {code} (лог: train_{cfg.run_ts}.log)")
    return {"returncode": code, "seconds": round(time.time() - started, 1), "cmd": cmd}


# --------------------------------------------------------------------------------------
# ЭТАП 5: install
# --------------------------------------------------------------------------------------
def find_traineddata(cfg: Config) -> Path | None:
    """Самая свежая модель, в которой есть сеть (компонент lstm).

    В каталоге модели tesstrain рядом лежит proto-model: та же unicharset, но
    БЕЗ сети (~12 КБ). Раньше выбирался самый новый файл, и вместо обученной
    модели устанавливалась эта заготовка — поэтому rus_gost «весил» 12 КБ.
    """
    candidates = [
        cfg.tesstrain_dir / "data" / f"{cfg.model_name}.traineddata",
        cfg.output_dir / f"{cfg.model_name}.traineddata",
        cfg.tesstrain_dir / f"{cfg.model_name}.traineddata",
    ]
    candidates += sorted((cfg.tesstrain_dir / "data").glob(f"**/{cfg.model_name}.traineddata"))
    existing = [p for p in candidates if p.is_file()]
    usable = [p for p in existing if has_lstm_network(p)]
    skipped = [p for p in existing if p not in usable]
    if skipped:
        logger.warning("Пропущены traineddata без сети lstm: %s",
                       ", ".join(f"{p.name} ({p.stat().st_size} Б)" for p in skipped[:5]))
    return max(usable, key=lambda p: p.stat().st_mtime) if usable else None


def stage_install(cfg: Config, args) -> dict:
    if args.dry_run:
        logger.info("[dry-run] скопировал бы %s.traineddata → %s и %s",
                    cfg.model_name, cfg.tessdata_dir,
                    cfg.teach_root / "trained_data" / f"{cfg.model_name}.traineddata")
        return {"installed": None}

    source = find_traineddata(cfg)
    if source is None:
        raise RuntimeError(
            f"Не найден полноценный {cfg.model_name}.traineddata с компонентом lstm "
            f"в {cfg.tesstrain_dir / 'data'}. Обычно это значит, что `lstmtraining "
            f"--stop_training` не сохранил модель: сменился алфавит (см. предупреждения "
            f"о символах вне алфавита и лог train_*.log).")
    if not has_lstm_network(source):
        raise RuntimeError(
            f"{source} ({source.stat().st_size} Б) не содержит сеть lstm — "
            f"это proto-model, а не обученная модель. Установка отменена.")

    target = cfg.tessdata_dir / f"{cfg.model_name}.traineddata"
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if target.is_file():
        backup_dir = cfg.tessdata_dir / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / f"{cfg.model_name}.{cfg.run_ts}.traineddata"
        shutil.copy2(target, backup)

    tmp = target.with_suffix(".traineddata.tmp")
    shutil.copy2(source, tmp)
    os.replace(tmp, target)
    logger.info("Установлено: %s (%.1f МБ)", target, target.stat().st_size / 1e6)

    # Копия в репозиторий: из неё Docker собирает образ и она версионируется в git,
    # поэтому модель не зависит от сабмодуля sub_modules/tesseract.
    git_copy = cfg.teach_root / "trained_data" / f"{cfg.model_name}.traineddata"
    git_copy.parent.mkdir(parents=True, exist_ok=True)
    git_tmp = git_copy.with_suffix(".traineddata.tmp")
    shutil.copy2(target, git_tmp)
    os.replace(git_tmp, git_copy)
    logger.info("git-копия модели → %s (%.1f МБ)", git_copy, git_copy.stat().st_size / 1e6)

    if shutil.which("tesseract"):
        env = os.environ.copy()
        env["TESSDATA_PREFIX"] = str(cfg.tessdata_dir)
        result = subprocess.run(["tesseract", "--list-langs"], env=env, capture_output=True, text=True)
        listing = (result.stdout or "") + (result.stderr or "")
        if cfg.model_name in listing:
            logger.info("tesseract видит '%s'. Поставь OCR_LANG=%s в .env", cfg.model_name, cfg.model_name)
        else:
            logger.warning("tesseract --list-langs не видит %s — проверь TESSDATA_PREFIX", cfg.model_name)

    return {"installed": str(target), "source": str(source),
            "backup": str(backup) if backup else None,
            "size_mb": round(target.stat().st_size / 1e6, 2),
            "trained_data": str(git_copy),
            "components": sorted(traineddata_components(target))}


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Дообучение Tesseract на txt-корпусе pdf_processors",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = parser.add_argument_group("источник текста")
    src.add_argument("--corpus-txt", default=env_str("TRAINING_CORPUS_TXT", DEFAULT_CORPUS_TXT),
                     help="txt-корпус, который пишет TextCorpusStorage")
    src.add_argument("--no-txt", action="store_true", help="не читать txt-корпус")
    src.add_argument("--results-dir", action="append", help="каталог с txt/json результатами (results/txt)")
    src.add_argument("--from-db", action="store_true", help="дополнительно взять строки из TokenStorage")
    src.add_argument("--db-path", default=env_str("TOKENS_DB_PATH", DEFAULT_DB))
    src.add_argument("--text-file", action="append", help="дополнительный .txt")

    paths = parser.add_argument_group("пути и модель")
    paths.add_argument("--teach-root", default=None)
    paths.add_argument("--lang", default=env_str("FINETUNE_LANG", "rus"))
    paths.add_argument("--training-text", default=None)
    paths.add_argument("--gt-dir", default=None)
    paths.add_argument("--model-name", default=env_str("FINETUNE_MODEL_NAME", DEFAULT_MODEL))
    paths.add_argument("--start-model", default=env_str("FINETUNE_START_MODEL", DEFAULT_START_MODEL))
    paths.add_argument("--log-dir", default="results/finetune/logs")

    text = parser.add_argument_group("подготовка строк")
    text.add_argument("--min-len", type=int, default=3)
    text.add_argument("--max-len", type=int, default=100, help="перенос длинных строк, 0 = не резать")
    text.add_argument("--limit", type=int, default=0)
    text.add_argument("--repeat", type=int, default=1)
    text.add_argument("--no-dedupe", action="store_true")
    text.add_argument("--no-charset-filter", action="store_true",
                      help="не фильтровать символы вне алфавита модели (ломает --stop_training)")
    text.add_argument("--extra-chars", default=env_str("FINETUNE_EXTRA_CHARS", ""),
                      help="доп. символы к алфавиту модели, напр. IVX (римские цифры)")

    run = parser.add_argument_group("запуск")
    run.add_argument("--split-script", default=None)
    run.add_argument("--split-cwd", default=None)
    run.add_argument("--split-arg", action="append")
    run.add_argument("--split-max-len", type=int, default=200)
    run.add_argument("--samples-limit", type=int, default=env_int("FINETUNE_SAMPLES_LIMIT", 3000),
                     help="сколько сэмплов генерировать, 0 = все строки корпуса")
    run.add_argument("--fonts-conf", default=env_str("FONTCONFIG_FILE", ""))
    run.add_argument("--font-name", default=env_str("GOST_FONT_NAME", ""), help="напр. 'GOST 2.304'")
    run.add_argument("--make-target", default="training")
    run.add_argument("--make-var", action="append")
    run.add_argument("--max-iterations", type=int, default=env_int("FINETUNE_MAX_ITERATIONS", 10000))
    run.add_argument("--epochs", type=int, default=0)
    run.add_argument("--gt-backup", action="store_true")
    run.add_argument("--fresh", action="store_true", help="удалить чекпойнты data/rus_gost")
    run.add_argument("--skip", action="append", choices=STAGES, default=[])
    run.add_argument("--stop-after", choices=STAGES, default=None)
    run.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    load_env()
    args = parse_args(argv)
    cfg = build_config(args)
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    active = [stage for stage in STAGES if stage not in set(args.skip)]
    if args.stop_after:
        if args.stop_after not in active:
            logger.error("--stop-after=%s уже в --skip", args.stop_after)
            return 2
        active = active[: active.index(args.stop_after) + 1]

    logger.info("teach_root   = %s", cfg.teach_root)
    logger.info("txt-корпус   = %s", args.corpus_txt)
    logger.info("langdata     = %s", cfg.training_text)
    logger.info("unicharset   = %s", cfg.unicharset)
    base_chars = load_unicharset_chars(cfg.unicharset)
    extra_chars = "".join(sorted({ch for ch in (cfg.extra_chars or "") if not ch.isspace()}))
    if base_chars:
        logger.info("алфавит      = %d базовых + %d доп. (%s)",
                    len(base_chars), len(extra_chars), " ".join(extra_chars) or "—")
    logger.info("ground-truth = %s", cfg.gt_dir)
    logger.info("generator    = %s", cfg.split_script)
    logger.info("fonts.conf   = %s", cfg.fonts_conf)
    logger.info("MODEL_NAME=%s START_MODEL=%s MAX_ITERATIONS=%d", cfg.model_name, cfg.start_model, cfg.max_iterations)
    logger.info("Этапы: %s%s", " → ".join(active), "  [DRY-RUN]" if args.dry_run else "")

    problems, warnings = preflight(cfg, active, args)
    for warning in warnings:
        logger.warning(warning)
    if problems:
        for problem in problems:
            logger.error(problem)
        if not args.dry_run:
            return 2

    report = {"run_ts": cfg.run_ts, "config": cfg.as_dict(), "args": {"corpus_txt": args.corpus_txt},
              "stages": {}, "ok": False}
    started = time.time()
    handlers = {"collect": stage_collect, "clean": stage_clean, "split": stage_split,
                "train": stage_train, "install": stage_install}
    try:
        for stage in active:
            logger.info("=" * 72)
            logger.info("ЭТАП %s", stage.upper())
            stage_started = time.time()
            info = handlers[stage](cfg, args) or {}
            info.update(ok=True, seconds=round(time.time() - stage_started, 1))
            report["stages"][stage] = info
        report["ok"] = True
    except KeyboardInterrupt:
        logger.warning("Остановлено пользователем")
        report["error"] = "KeyboardInterrupt"
        return 130
    except Exception as exc:
        logger.error("Этап упал: %s", exc)
        report["error"] = str(exc)
        return 1
    finally:
        report["total_seconds"] = round(time.time() - started, 1)
        report_path = cfg.log_dir / f"report_{cfg.run_ts}.json"
        try:
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("Отчёт: %s (%.1f c)", report_path, report["total_seconds"])
        except Exception as exc:
            logger.warning("Не удалось записать отчёт: %s", exc)

    if report["ok"] and "install" in active and not args.dry_run:
        logger.info("Готово. OCR_LANG=%s (или %s+%s) в .env и перезапуск приложения.",
                    cfg.model_name, cfg.model_name, cfg.start_model)
    return 0


if __name__ == "__main__":
    sys.exit(main())