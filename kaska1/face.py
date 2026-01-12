import cv2
import numpy as np
import pickle
import insightface
from insightface.app import FaceAnalysis

DB_FILE = "faces_db.pkl"
CONFIDENCE_THRESHOLD = 0.5

print("Загрузка БД")
with open(DB_FILE, 'rb') as f:
    db = pickle.load(f)
    known_embeds = db["embeddings"]
    known_names = db["names"]

print(f"Загружено {len(known_names)} лиц.")

app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret: break
    faces = app.get(frame)
    for face in faces:
        # Матричное умножение 
        sims = np.dot(known_embeds, face.embedding)
        
        # Находим индекс самого похожего
        best_idx = np.argmax(sims)
        max_sim = sims[best_idx]
        
        if max_sim > CONFIDENCE_THRESHOLD:
            name = known_names[best_idx]
            color = (0, 255, 0) # Зеленый
            text = f"{name} ({int(max_sim*100)}%)"
        else:
            name = "Unknown"
            color = (0, 0, 255) # Красный
            text = "Unknown"

        # Отрисовка
        box = face.bbox.astype(int)
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
        
        # Фон для текста, чтобы читалось
        cv2.rectangle(frame, (box[0], box[1]-25), (box[0]+200, box[1]), color, -1)
        cv2.putText(frame, text, (box[0]+5, box[1]-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow('Face Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()