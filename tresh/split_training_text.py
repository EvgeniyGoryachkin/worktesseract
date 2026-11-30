import os
import random
import pathlib
import subprocess

training_text_file = 'results/training_corpus.txt'
output_directory = 'sub_modules/tesstrain/data/rus_gost-ground-truth'
unicharset_file = 'sub_modules/langdata_lstm/rus/rus.unicharset'

unicharset_path = str(pathlib.Path(unicharset_file).resolve())
assert os.path.exists(unicharset_path), f"Unicharset не найден: {unicharset_path}"

if not os.path.exists(output_directory):
    os.makedirs(output_directory, exist_ok=True)

my_env = os.environ.copy()
my_env['FONTCONFIG_FILE'] = str(pathlib.Path.home() / 'ocr_project/minimal_fonts.conf')
my_env.pop('FONTCONFIG_PATH', None)

lines = []
with open(training_text_file, 'r') as input_file:
    for line in input_file.readlines():
        line = line.strip()
        if line and len(line) <= 200:
            lines.append(line)

print(f"Всего строк: {len(lines)}")

random.shuffle(lines)
count = 30000
lines = lines[:count]

line_count = 0
success_count = 0
fail_count = 0

for line in lines:
    file_base_name = f'rus_{line_count}'                                  # ← было ниже
    line_training_text = os.path.join(output_directory, f'{file_base_name}.gt.txt')
    
    with open(line_training_text, 'w') as output_file:
        output_file.write(line)
    
    file_base_name = f'rus_{line_count}'
    box_file = f'{output_directory}/{file_base_name}.box'
    
    try:
        subprocess.run([
            'text2image',
            '--font=GOST 2.304',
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
            
    except subprocess.CalledProcessError as e:
        for ext in ['.tif', '.box', '.gt.txt']:
            f = f'{output_directory}/{file_base_name}{ext}'
            if os.path.exists(f):
                os.remove(f)
        fail_count += 1
    
    if line_count % 500 == 0:
        print(f"Обработано: {line_count}, успешно: {success_count}, ошибок: {fail_count}")
    
    line_count += 1

print(f"\n=== ГОТОВО ===")
print(f"Всего: {line_count}, успешно: {success_count}, ошибок: {fail_count}")