import os
import glob

# Person -> 0
# Helmet -> 1
# Headwear -> 2

datasets = {
    'siabar-2': {
        'path': './PPE-Dataset-for-Workplace-Safety-1', 
        'mapping': {1: 1, 2: 0} 
    },
    'ufpb-7sswq': {
        'path': './hat/cap-detector-12', 
        'mapping': {0: 2}
    },
    'data-labelling': {
        'path': './BaseballCap-2',
        'mapping': {1: 2}
    },
    'lennar-computer-vision-platform': {
        'path': './Workplace-Safety-and-PPE-Detection-1', 
        'mapping': {3: 1, 8: 0} 
    },
    'zaki-chowdhury-ktnqv': {
        'path': './Workplace-Safety-Ditection-Using-Computer-Vision-1', 
        'mapping': {0: 1, 5: 0} 
    },
    'bangga': {
        'path': './PPE-0.3-1', 
        'mapping': {3: 1, 5: 0} 
    },
    'october-person-2-wwcbo': {
        'path': './Person-Person-Person-1', 
        'mapping': {0: 0} 
    },
}

def convert_labels():
    for name, config in datasets.items():
        folder_path = config['path']
        mapping = config.get('mapping')
        force_cls = config.get('force_class')
        files = glob.glob(os.path.join(folder_path, '**', '*.txt'), recursive=True)
        count = 0
        for file in files:
            if file.endswith('classes.txt') or 'README' in file: continue
            with open(file, 'r') as f:
                lines = f.readlines()
                
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    current_id = int(parts[0])
                except ValueError:
                    continue  # Битая строка

                new_id = None

                if force_cls is not None:
                    # Если включен режим "Всё в одну кучу"
                    new_id = force_cls
                elif mapping and current_id in mapping:
                    # Если есть маппинг
                    new_id = mapping[current_id]

                # Если ID валидный - сохраняем строку с НОВЫМ ID
                if new_id is not None:
                    # Формируем строку: <NewID> <x> <y> <w> <h>
                    new_line = f"{new_id} {' '.join(parts[1:])}\n"
                    new_lines.append(new_line)

            # Записываем файл один раз после обработки всех строк
            if len(new_lines) > 0:
                with open(file, 'w') as f:
                    f.writelines(new_lines)
                count += 1

        print(f"✅ Готово. Файлов с валидной разметкой: {count}")

if __name__ == "__main__":
    convert_labels()