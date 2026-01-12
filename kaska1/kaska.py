import cv2
from ultralytics import YOLO
import time
import math

# Try to import TTS helper from `audio.py`. If unavailable, use a safe fallback.
try:
    from audio import text_to_speech_stream
except Exception:
    def text_to_speech_stream(text):
        # Fallback: print to console (no audio). Keep function signature.
        print(f"TTS fallback: {text}")

def run_custom_camera():
    # 1. Загрузка модели
    model_path = "runs/runs/detect/wagon_number2/weights/best.pt"
    try:
        model = YOLO(model_path)
    except Exception:
        print(f"⚠️ Custom model '{model_path}' not found. Downloading/using standard YOLOv8n.")
        model = YOLO("yolov8n.pt")

    # 2. Инициализация камеры (попробуй 0, если нет — 1 или 2)
    cap = cv2.VideoCapture(0)
    
    # Принудительно ставим разрешение (иногда помогает драйверу)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480) 

    if not cap.isOpened():
        print("❌ Ошибка: Не удалось открыть камеру.")
        return

    print("✅ Камера запущена. Нажми 'q' для выхода.")

    # Cooldown mapping to avoid repeated messages for same detected person
    # Key: rounded centroid tuple, Value: last alert timestamp
    alert_cooldown = 5.0  # seconds
    last_alert_for = {}
    
    frame_count = 0
    skip_frames = 3 # Run inference every N frames (increase if still laggy)
    last_boxes = []
    last_cls_ids = []

    while True:
        # Читаем кадр
        success, frame = cap.read()
        
        if not success:
            print("⚠️ Предупреждение: Пустой кадр (камера отвалилась или занята).")
            continue # Или break, если это критично

        frame_count += 1
        
        # Инференс запускаем только каждый N-й кадр
        if frame_count % skip_frames == 0:
            # Инференс (verbose=False чтобы не засорять консоль)
            results = model.predict(frame, verbose=False, conf=0.45)
            
            # Анализ результатов: получаем боксы и классы
            res = results[0]
            
            try:
                boxes = res.boxes.xyxy.cpu().numpy()
                cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                
                # Сохраняем для следующих кадров
                last_boxes = boxes
                last_cls_ids = cls_ids
            except Exception:
                # Если что-то пошло не так с форматом результата
                boxes = []
                cls_ids = []
                last_boxes = []
                last_cls_ids = []
        else:
            # Используем результаты прошлого кадра
            boxes = last_boxes
            cls_ids = last_cls_ids

        # Отрисовка боксов вручную (так быстрее, чем res.plot() каждый раз)
        # Если мы пропустили кадр, res у нас нет, поэтому рисуем сами
        annotated_frame = frame.copy()
        
        # Логика определения касок
        persons = []
        helmets = []
        
        # Сначала соберем списки для логики
        for box, cid in zip(boxes, cls_ids):
             x1, y1, x2, y2 = box.astype(int)
             if cid == 0:
                 persons.append((x1, y1, x2, y2))
             elif cid == 1:
                 helmets.append((x1, y1, x2, y2))
                 # Рисуем каску (желтый)
                 cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                 cv2.putText(annotated_frame, "Helmet", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Рисуем людей и проверяем
        
        # Helper: compute IoU between two boxes
        def iou(a, b):
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            xi1 = max(ax1, bx1)
            yi1 = max(ay1, by1)
            xi2 = min(ax2, bx2)
            yi2 = min(ay2, by2)
            inter_w = max(0, xi2 - xi1)
            inter_h = max(0, yi2 - yi1)
            inter = inter_w * inter_h
            area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
            area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0.0

        now = time.time()
        for pbox in persons:
            px1, py1, px2, py2 = pbox
            # centroid rounded to integers for stable keys
            cx = int((px1 + px2) / 2)
            cy = int((py1 + py2) / 2)
            key = (round(cx / 20), round(cy / 20))

            wearing = False
            # If any helmet overlaps sufficiently or helmet center is inside person box -> wearing
            for hbox in helmets:
                if iou(pbox, hbox) > 0.05:
                    wearing = True
                    break
                hx1, hy1, hx2, hy2 = hbox
                hcx = (hx1 + hx2) / 2
                hcy = (hy1 + hy2) / 2
                if (hcx >= px1 and hcx <= px2 and hcy >= py1 and hcy <= py2):
                    wearing = True
                    break
            
            # Цвет рамки человека: Зеленый (ок) или Красный (нет каски)
            color = (0, 255, 0) if wearing else (0, 0, 255)
            label = "Safe" if wearing else "NO HELMET"
            
            cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), color, 2)
            cv2.putText(annotated_frame, label, (px1, py1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Decide whether to speak based on cooldown
            last = last_alert_for.get(key, 0)
            if now - last >= alert_cooldown and frame_count % skip_frames == 0: # Speak only on inference frames to avoid spam check?
                # Actually logic is robust due to timestamp check
                if now - last >= alert_cooldown:
                     last_alert_for[key] = now
                     if wearing:
                         pass # Silent on safe? Or "Good job"
                         # Optionally: text_to_speech_stream("Спасибо, что в каске!")
                     else:
                         # Person without helmet — ask to wear helmet
                         try:
                             text_to_speech_stream("Пожалуйста, наденьте каску для безопасности.")
                         except Exception as e:
                             print(f"TTS error: {e}")

        # Показываем окно
        cv2.imshow("YOLO Real-Time", annotated_frame)

        # Выход по кнопке 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_custom_camera()
    
    
    
    
