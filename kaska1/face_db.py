import os
import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis
from tqdm import tqdm

SOURCE_FOLDER = "faces"  # Папка с вашими фото
DB_FILE = "faces_db.pkl" # Куда сохраним базу

app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

embeddings = []
names = []
errors = []

print(f"Обработка папки '{SOURCE_FOLDER}'")

files = [f for f in os.listdir(SOURCE_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

for filename in tqdm(files):
    path = os.path.join(SOURCE_FOLDER, filename)
    img = cv2.imread(path)
    if img is None:
        errors.append(f"{filename}: Не удалось прочитать файл")
        continue
    
    faces = app.get(img)
    
    if len(faces) == 0:
        errors.append(f"{filename}: Лицо не найдено")
        continue
    
    # Если лиц несколько, берем самое большое
    # Сортируем по площади (bbox[2]-bbox[0]) * (bbox[3]-bbox[1])
    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)
    face = faces[0]
    
    # Имя берем из названия файла (убираем .jpeg и заменяем _ на пробелы)
    name = os.path.splitext(filename)[0].replace("_", " ").replace("-", " ")
    
    embeddings.append(face.embedding)
    names.append(name)

data = {
    "embeddings": np.array(embeddings),
    "names": names
}

with open(DB_FILE, 'wb') as f: pickle.dump(data, f)

print(f"\n ГОтово! Обработано {len(names)} лиц.")

if errors:
    print("\nПроблемные файлы:")
    for err in errors: print(err)