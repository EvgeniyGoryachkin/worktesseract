# -*- coding: utf-8 -*-
"""
code_masks.py — нормализация обозначений по МАСКАМ (формам), без снапа к значениям.

Маска хранит только класс каждой позиции: цифра / заглавная / строчная / фикс. символ.
Значения цифр НЕ хранятся, поэтому 9633 и 9634 равноправны и не подменяются.

Чинит:  букву в цифровой позиции (МЗ->М3, АМб->АМ6, Н1И->Н11),
        цифру в буквенной позиции (Г0СТ->ГОСТ),
        фиксированный префикс (Сб-->Св-),
        пробелы и дефисы (Г0СТ2246-70 -> ГОСТ 2246-70).
НЕ чинит: цифру в цифровой позиции (3<->5) — это ошибка распознавания, не класса.

Совместим по интерфейсу с CodeFixer: process(gray, text) / process_text(text).
"""

from __future__ import annotations

import os
import re
import csv
import sys
from collections import Counter, defaultdict

CYR_U = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
CYR_L = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"

TO_DIG = {"О": "0", "о": "0", "O": "0", "З": "3", "з": "3", "б": "6", "Б": "6",
          "В": "8", "B": "8", "Ч": "4", "И": "1", "I": "1", "l": "1", "|": "1",
          "S": "5", "s": "5", "ё": "0", "Ё": "0"}
TO_UP = {"0": "О", "3": "З", "6": "Б", "8": "В", "4": "Ч"}
TO_LOW = {"0": "о", "3": "з", "6": "б", "8": "в", "4": "ч"}

CONF = {frozenset(p) for p in [
    ("0", "О"), ("0", "о"), ("3", "З"), ("3", "з"), ("6", "б"), ("6", "Б"),
    ("8", "В"), ("4", "Ч"), ("1", "И"), ("1", "l"), ("1", "|"), ("5", "S"),
    ("б", "в"), ("в", "6"), ("Ь", "6"), ("З", "3"), ("2", "Z"), ("е", "Ё"),
    ("3", "5"), ("6", "5"), ("9", "5"), ("7", "1"), ("0", "O"),
]}

KEYWORDS = ["ГОСТ", "ОСТ", "ТУ", "Св", "Пр", "КЛАБ", "ЭА", "Ст",
            "ПФ", "ГФ", "МЛ", "НЦ", "ХВ", "ХС", "ЭП", "АК", "КО", "МС",
            "ФЛ", "ВЛ", "БТ", "ШХ"]

N = "0-9ОOЗзбБВЧИlI|"
PATTERNS = [
    re.compile(rf"\bГ[О0O][СC][ТT]\s*[{N}.]{{2,10}}\s*[-—–]\s*[{N}]{{2,4}}"),
    re.compile(rf"\b[О0O][СC][ТT]\s*\d[А-ЯЁ]?\s*[А-ЯЁ]{{1,3}}\.[{N}]{{3}}\.[{N}]{{3}}"),
    re.compile(rf"\b[О0O][СC][ТT]\s*[0-9А-ЯЁа-яё]{{0,5}}\.?\s*[{N}.]{{2,10}}\s*[-—–]\s*[{N}]{{2,4}}"),
    re.compile(rf"\b[ТT][УY]\s*[{N}]{{2}}\s*[-—–]\s*[{N}]{{2}}\s*[-—–]\s*[{N}]{{3}}\s*[-—–]\s*[{N}]{{2,4}}"),
    re.compile(r"\bС[ЁёЕе]?[вб6ВB]\s*[-—–]\s*[0-9А-ЯЁа-яё]{4,18}"),
    re.compile(rf"\b(Э[АЯ]|ПФ|ГФ|МЛ|НЦ|ХВ|ХС|ЭП|АК|КО|МС|ФЛ|ВЛ|БТ)\s*[-—–]\s*[{N}]{{2,4}}(?:\s*/\s*[{N}]{{1,2}})?"),
    re.compile(rf"\b[А-ЯЁ]{{3,5}}\.[{N}]{{6}}\.[{N}]{{3}}"),
    re.compile(rf"\b[{N}]\s*[-—–]\s*Пр\s*[{N}]\b"),
    re.compile(rf"\b[{N}]{{5}}\s*[-—–]\s*[{N}]{{2}}\b"),
    re.compile(r"\bСт[0-9][а-я]{2}\b"),
    re.compile(rf"\b[{N}]{{2}}Х[{N}A-ЯЁ]{{3,10}}\b"),
    re.compile(rf"\bШХ[{N}]{{2}}[А-ЯЁ]{{0,2}}\b"),
    re.compile(rf"\bУ[{N}]{{1,2}}А?\b"),
]


def build_mask(code: str):
    """Класс каждой позиции. Пробелы сохраняются как фикс. символы."""
    kw = next((k for k in sorted(KEYWORDS, key=len, reverse=True)
               if code.startswith(k)), None)
    slots = []
    for i, ch in enumerate(code):
        if kw and i < len(kw):
            slots.append(("lit", ch))
        elif ch.isdigit():
            slots.append(("D", None))
        elif ch in CYR_U:
            slots.append(("L", None))
        elif ch in CYR_L:
            slots.append(("l", None))
        else:
            slots.append(("lit", ch))
    return tuple(slots)


def strip_spaces(slots):
    return tuple(s for s in slots if not (s[0] == "lit" and s[1] == " "))


def restore_spaces(fixed_nospace: str, mask) -> str:
    it = iter(fixed_nospace)
    out = []
    for kind, val in mask:
        out.append(" " if (kind == "lit" and val == " ") else next(it))
    return "".join(out)


def slot_ok(ch, kind, val):
    if kind == "lit":
        return ch == val
    if kind == "D":
        return ch.isdigit()
    if kind == "L":
        return ch in CYR_U
    return ch in CYR_L


def fix_char(ch, kind, val):
    """Возвращает исправленный символ или None, если починка небезопасна."""
    if slot_ok(ch, kind, val):
        return ch
    if kind == "lit":
        return val if frozenset((ch, val)) in CONF else None
    if kind == "D":
        return TO_DIG.get(ch)
    if kind == "L":
        if ch in CYR_L:
            return ch.upper()
        return TO_UP.get(ch)
    if ch in CYR_U:
        return ch.lower()
    return TO_LOW.get(ch)


def repair(token: str, mask):
    """(результат, число правок) либо (None, 99). Пробелы игнорируются при матчинге."""
    tok = re.sub(r"\s+", " ", token).strip().replace("—", "-").replace("–", "-")
    tok = re.sub(r"\s*-\s*", "-", tok)
    ns = tok.replace(" ", "")
    mns = strip_spaces(mask)
    variants = [ns]
    if len(ns) - len(mns) in (1, 2):          # вставленный мусор: СЁв-, АМбё
        for i in range(len(ns)):
            variants.append(ns[:i] + ns[i + 1:])
        if len(ns) - len(mns) == 2:
            for i in range(len(ns)):
                for j in range(i + 1, len(ns)):
                    variants.append(ns[:i] + ns[i + 1:j] + ns[j + 1:])
    best = None
    for cand in variants:
        if len(cand) != len(mns):
            continue
        out, n = [], 0
        ok = True
        for ch, (kind, val) in zip(cand, mns):
            f = fix_char(ch, kind, val)
            if f is None:
                ok = False
                break
            out.append(f)
            n += (f != ch)
        if ok and (best is None or n < best[1]):
            best = (restore_spaces("".join(out), mask), n)
    return best if best else (None, 99)


def family_of(slots):
    fam = []
    for kind, val in slots:
        if kind == "lit" and (val in CYR_U or val in CYR_L):
            fam.append(val)
        else:
            break
    return "".join(fam)


def extract_codes(text: str):
    out = []
    for p in PATTERNS:
        out.extend(re.sub(r"\s+", " ", m.group(0)).strip() for m in p.finditer(text))
    return out


class MaskFixer:
    def __init__(self, lang="rus_gost", debug=False,
                 codes_file="codes_seed.txt", corpus_file="codes_corpus.txt",
                 max_repairs=4, enabled=None, **kw):
        self.debug = debug
        self.max_repairs = max_repairs
        self.enabled = (os.environ.get("TT_CODES", "1") != "0") if enabled is None else enabled
        self.masks = {}          # mask -> count
        self.values = Counter()  # значения — только для мягкого отчёта
        for path in (codes_file, corpus_file):
            if path and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        if "\t" in line:
                            line = line.split("\t")[-1].strip()
                        self.values[line] += 1
                        m = build_mask(line)
                        self.masks[m] = self.masks.get(m, 0) + 1
        self.by_family = defaultdict(list)
        for m in self.masks:
            self.by_family[family_of(m)].append(m)
        self.report = []
        if self.debug:
            print(f"  [masks] значений={len(self.values)}, масок={len(self.masks)}, "
                  f"семейств={len(self.by_family)}")

    def _log(self, m):
        if self.debug:
            print("  [masks]", m)

    def _fix_token(self, tok):
        probe = build_mask(re.sub(r"\s+", " ", tok).strip()
                           .replace("—", "-").replace("–", "-"))
        fam = family_of(strip_spaces(probe))
        cands = self.by_family.get(fam) or self.by_family.get("") or []
        if not cands:
            cands = [m for ms in self.by_family.values() for m in ms]
        best, best_n, best_m = None, 99, None
        for m in cands:
            fixed, n = repair(tok, m)
            if fixed is not None and n < best_n:
                best, best_n, best_m = fixed, n, m
        if best is None or best_n > self.max_repairs:
            self.report.append({"token": tok, "status": "unknown", "fixed": "", "repairs": 0})
            return tok
        status = "ok" if best_n == 0 else "repaired"
        if best_n == 0 and best not in self.values:
            status = "new-value"          # значение не встречалось — НЕ меняем, только помечаем
        self.report.append({"token": tok, "status": status, "fixed": best, "repairs": best_n})
        if best != tok:
            self._log(f"'{tok}' -> '{best}' (правок {best_n})")
        return best

    def process(self, gray, text):
        if not text or not self.enabled or not self.masks:
            return text
        try:
            for p in PATTERNS:
                text = p.sub(lambda m: self._fix_token(m.group(0)), text)
        except Exception as e:
            self._log(f"ОШИБКА, текст без изменений: {e}")
        return text

    def process_text(self, text):
        return self.process(None, text)

    def write_report(self, path):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["token", "status", "fixed", "repairs"],
                               delimiter=";")
            w.writeheader()
            w.writerows(self.report)


TESTS = [
    ("Сб-04Х19Н11МЗ Г0СТ2246-70", "Св-04Х19Н11М3 ГОСТ 2246-70"),
    ("Св-10Х16Н25АМбё ГОСТ 2246-70", "Св-10Х16Н25АМ6 ГОСТ 2246-70"),
    ("Св-04Х19НИИМ3 ГОСТ 2246-70", "Св-04Х19Н11М3 ГОСТ 2246-70"),
    ("ОСТ 5Р.9655-2015:", "ОСТ 5Р.9655-2015:"),          # значение НЕ подменяется
    ("ОСТ 5Р.9634-2015.", "ОСТ 5Р.9634-2015."),
    ("ОСТВ5ыР.9374-81", "ОСТ В5Р.9374-81"),
    ("КЛАБ.716551.012 в трубах", "КЛАБ.716551.012 в трубах"),
    ("ТУ 29-02-889-94.", "ТУ 29-02-889-94."),
    ("шрифт 6-Пр5 ГОСТ 26.020-80", "шрифт 6-Пр5 ГОСТ 26.020-80"),
    ("эмаль ПФ-115 (2) серая ГОСТ 6465-76.", "эмаль ПФ-115 (2) серая ГОСТ 6465-76."),
    ("Г0СТ 26.020-80", "ГОСТ 26.020-80"),
    ("Св-08Г25", "Св-08Г2С"),
]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Масочная нормализация обозначений")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("test"); t.add_argument("--seed", default="codes_seed.txt")
    m = sub.add_parser("masks"); m.add_argument("--seed", default="codes_seed.txt")
    f = sub.add_parser("fix"); f.add_argument("src"); f.add_argument("-o", "--out")
    f.add_argument("--report", default=None); f.add_argument("--seed", default="codes_seed.txt")
    h = sub.add_parser("harvest"); h.add_argument("folder")
    h.add_argument("-o", "--out", default="codes_corpus.txt")
    h.add_argument("--seed", default="codes_seed.txt")
    a = ap.parse_args()

    if a.cmd == "test":
        fx = MaskFixer(codes_file=a.seed, corpus_file=None)
        ok = 0
        for src, want in TESTS:
            got = fx.process_text(src)
            good = got == want
            ok += good
            print(("OK  " if good else "FAIL"), src, "->", got)
            if not good:
                print("     ожидалось:", want)
        print(f"\n{ok}/{len(TESTS)}")

    elif a.cmd == "masks":
        fx = MaskFixer(codes_file=a.seed, corpus_file=None)
        rows = sorted(fx.masks.items(), key=lambda kv: -kv[1])
        print(f"масок: {len(rows)}\n")
        for m, n in rows:
            s = "".join(v if k == "lit" else {"D": "#", "L": "Б", "l": "б"}[k]
                        for k, v in m)
            print(f"{n:4d}  {s}")

    elif a.cmd == "fix":
        fx = MaskFixer(codes_file=a.seed, debug=True)
        with open(a.src, encoding="utf-8") as fh:
            res = fx.process_text(fh.read())
        print(res)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(res)
        if a.report:
            fx.write_report(a.report)
            print("отчёт:", a.report)

    elif a.cmd == "harvest":
        cnt = Counter()
        txts = []
        for nm in sorted(os.listdir(a.folder)):
            p = os.path.join(a.folder, nm)
            if nm.lower().endswith(".txt"):
                with open(p, encoding="utf-8") as fh:
                    txts.append(fh.read())
            elif nm.lower().endswith(".pdf"):
                try:
                    from ocr_processor import OCRProcessor
                    with open(p, "rb") as fh:
                        txts.append(OCRProcessor(dpi=300, lang="rus_gost",
                                                 production_mode=True)
                                    .extract_text(fh.read(), nm))
                except Exception as e:
                    print("пропуск", nm, e)
        for t in txts:
            cnt.update(extract_codes(t))
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write("# частоты обозначений из корпуса; выверьте и оставьте валидное\n")
            for c, n in cnt.most_common():
                fh.write(f"{n}\t{c}\n")
        print(f"{len(cnt)} уникальных обозначений -> {a.out}")


if __name__ == "__main__":
    main()