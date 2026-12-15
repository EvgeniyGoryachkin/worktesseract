#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""split_training_text.py — генерация ground-truth для tesstrain через text2image.

По умолчанию читает results/training_corpus.txt и пишет в
sub_modules/tesstrain/data/rus_gost-ground-truth. Пути можно переопределить —
именно так finetune_tesseract.py передаёт текст, отфильтрованный по алфавиту
модели (смена алфавита ломает lstmtraining --stop_training).
"""

import argparse
import os
import pathlib
import random
import subprocess

DEFAULT_TRAINING_TEXT = 'results/training_corpus.txt'
DEFAULT_OUTPUT_DIR = 'sub_modules/tesstrain/data/rus_gost-ground-truth'
DEFAULT_UNICHARSET = 'sub_modules/langdata_lstm/rus/rus.unicharset'
DEFAULT_FONT = 'GOST 2.304'
DEFAULT_LIMIT = 30000
DEFAULT_MAX_LEN = 200


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Генерация ground-truth через text2image")
    parser.add_argument('--training-text', default=DEFAULT_TRAINING_TEXT,
                        help='txt с обучающими строками')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR,
                        help='каталог ground-truth')
    parser.add_argument('--unicharset', '--unicharset-file', dest='unicharset',
                        default=DEFAULT_UNICHARSET, help='алфавит модели')
    parser.add_argument('--font', default=DEFAULT_FONT, help='шрифт для text2image')
    parser.add_argument('--fonts-conf',
                        default=str(pathlib.Path.home() / 'ocr_project/minimal_fonts.conf'))
    parser.add_argument('--limit', type=int, default=DEFAULT_LIMIT,
                        help='сколько строк генерировать (0 = все)')
    parser.add_argument('--max-len', type=int, default=DEFAULT_MAX_LEN)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    unicharset_path = str(pathlib.Path(args.unicharset).resolve())
    if not os.path.exists(unicharset_path):
        raise SystemExit(f"Unicharset не найден: {unicharset_path}")

    output_directory = args.output_dir
    os.makedirs(output_directory, exist_ok=True)

    my_env = os.environ.copy()
    my_env['FONTCONFIG_FILE'] = str(args.fonts_conf)
    my_env.pop('FONTCONFIG_PATH', None)

    lines = []
    with open(args.training_text, 'r', encoding='utf-8', errors='replace') as input_file:
        for line in input_file:
            line = line.strip()
            if line and len(line) <= args.max_len:
                lines.append(line)

    print(f"Всего строк: {len(lines)}")

    random.shuffle(lines)
    if args.limit and args.limit > 0:
        lines = lines[:args.limit]

    line_count = 0
    success_count = 0
    fail_count = 0

    for line in lines:
        file_base_name = f'rus_{line_count}'
        line_training_text = os.path.join(output_directory, f'{file_base_name}.gt.txt')

        with open(line_training_text, 'w', encoding='utf-8') as output_file:
            output_file.write(line)

        box_file = f'{output_directory}/{file_base_name}.box'

        try:
            subprocess.run([
                'text2image',
                f'--font={args.font}',
                f'--text={line_training_text}',
                f'--outputbase={output_directory}/{file_base_name}',
                '--max_pages=1',
                '--strip_unrenderable_words',
                '--leading=24',
                '--xsize=3600',
                '--ysize=600',
                '--char_spacing=1.0',
                '--exposure=0',
                f'--unicharset_file={unicharset_path}'
            ], env=my_env, check=True, capture_output=True, text=True)

            if os.path.exists(box_file) and os.path.getsize(box_file) > 100:
                success_count += 1
            else:
                for ext in ['.tif', '.box', '.gt.txt']:
                    f = f'{output_directory}/{file_base_name}{ext}'
                    if os.path.exists(f):
                        os.remove(f)
                fail_count += 1

        except subprocess.CalledProcessError:
            for ext in ['.tif', '.box', '.gt.txt']:
                f = f'{output_directory}/{file_base_name}{ext}'
                if os.path.exists(f):
                    os.remove(f)
            fail_count += 1

        if line_count % 500 == 0:
            print(f"Обработано: {line_count}, успешно: {success_count}, ошибок: {fail_count}")

        line_count += 1

    print()
    print("=== ГОТОВО ===")
    print(f"Всего: {line_count}, успешно: {success_count}, ошибок: {fail_count}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
