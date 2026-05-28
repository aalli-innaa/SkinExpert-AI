from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
import os

app = Flask(__name__)

CONF_THRESHOLD      = float(os.getenv("AI_CONF_THRESHOLD",      "0.20"))
IMG_SIZE            = int(os.getenv("AI_IMG_SIZE",               "640"))
MIN_BOX_AREA_RATIO  = float(os.getenv("AI_MIN_BOX_AREA_RATIO",  "0.0"))

MODEL_PATH = 'best.pt'
if os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH)
    print("✅ Модель YOLOv8 успешно загружена")
else:
    print("❌ Ошибка: Файл best.pt не найден!")
    model = None

# Каскад Хаара — фронтальные лица
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
# Каскад для профильных лиц
profile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_profileface.xml'
)


def detect_face(img_bgr):
    """
    Мягкая проверка: ищем фронтальное лицо, потом профиль,
    потом зеркальный профиль. Блокируем только если вообще
    ничего не найдено ни одним из трёх каскадов.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Выравниваем яркость — помогает на тёмных фото
    gray = cv2.equalizeHist(gray)

    # 1. Фронтальное лицо (мягкие параметры)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,   # было 1.1 — теперь мягче
        minNeighbors=2,     # было 4 — теперь мягче
        minSize=(20, 20)    # было 30x30 — принимаем меньшие лица
    )
    if len(faces) > 0:
        return True, None

    # 2. Профиль (левый)
    profiles = profile_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=2,
        minSize=(20, 20)
    )
    if len(profiles) > 0:
        return True, None

    # 3. Профиль (правый) — зеркалим изображение
    gray_flip = cv2.flip(gray, 1)
    profiles_flip = profile_cascade.detectMultiScale(
        gray_flip,
        scaleFactor=1.05,
        minNeighbors=2,
        minSize=(20, 20)
    )
    if len(profiles_flip) > 0:
        return True, None

    # Ничего не найдено
    return False, (
        "Лицо не обнаружено на фото. "
        "Пожалуйста, загрузите чёткое фото лица."
    )


def calc_severity(count, score):
    """
    Комбинированный расчёт: 60% количество, 40% площадь.
    """
    if count == 0:
        return "NONE", 0.0

    count_score = min(count / 20.0, 1.0) * 100
    area_score  = min(score / 15.0, 1.0) * 100
    final       = count_score * 0.6 + area_score * 0.4

    if final < 20:
        severity = "MILD"
    elif final < 55:
        severity = "MODERATE"
    else:
        severity = "SEVERE"

    return severity, round(final, 2)


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image part"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if model is None:
        return jsonify({"error": "Модель не загружена"}), 503

    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({
                "error": "Не удалось прочитать изображение. Убедитесь что файл — корректное фото (JPG, PNG)."
            }), 400

        h_img, w_img = img.shape[:2]
        image_area = float(w_img * h_img) if (w_img and h_img) else 1.0

        # ── Проверка лица ──
        face_found, face_error = detect_face(img)

        if not face_found:
            return jsonify({
                "error": face_error,
                "tips": [
                    "Лицо должно быть чётко видно и занимать большую часть кадра.",
                    "Снимайте при хорошем равномерном освещении.",
                    "Избегайте масок, очков и сильных теней.",
                    "Фото должно быть резким, без смаза."
                ]
            }), 422

        # ── Анализ YOLO ──
        results = model.predict(
            source=img,
            conf=CONF_THRESHOLD,
            imgsz=IMG_SIZE,
            verbose=False
        )[0]

        boxes_raw = results.boxes
        count_raw = len(boxes_raw)
        print(f"📦 count_raw: {count_raw}")

        total_area = 0
        filtered = []
        if count_raw > 0:
            for box in boxes_raw:
                b = box.xyxy[0].tolist()
                bw = max(0.0, float(b[2] - b[0]))
                bh = max(0.0, float(b[3] - b[1]))
                area = bw * bh
                if (area / image_area) >= MIN_BOX_AREA_RATIO:
                    filtered.append((box, b, area))
                    total_area += area

        count = len(filtered)
        print(f"✅ count после фильтра: {count}")

        # Score
        if count > 0:
            mean_area = total_area / count
            score = round(count * (mean_area / 1000), 2)
        else:
            score = 0

        # Severity
        severity, final_score = calc_severity(count, score)
        print(f"🎯 severity={severity}, final_score={final_score}")

        # Bounding boxes
        boxes_payload = []
        max_conf = 0.0
        for (box, b, _area) in filtered:
            conf = float(box.conf[0]) if hasattr(box, "conf") and box.conf is not None else 0.0
            max_conf = max(max_conf, conf)
            boxes_payload.append({
                "x1": float(b[0]),
                "y1": float(b[1]),
                "x2": float(b[2]),
                "y2": float(b[3]),
                "confidence": conf
            })

        return jsonify({
            "acne_severity": severity,
            "score": score,
            "final_score": final_score,
            "count": count,
            "confidence": round(float(max_conf), 4) if count > 0 else 0.0,
            "image_width": int(w_img),
            "image_height": int(h_img),
            "boxes": boxes_payload,
            "debug": {
                "count_raw": int(count_raw),
                "conf_threshold": CONF_THRESHOLD,
                "imgsz": IMG_SIZE,
                "face_found": face_found
            }
        })

    except Exception as e:
        print(f"❌ Ошибка: {str(e)}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("🚀 SkinExpert AI запущен на http://localhost:5000")
    print(f"   CONF_THRESHOLD     = {CONF_THRESHOLD}")
    print(f"   IMG_SIZE           = {IMG_SIZE}")
    print(f"   MIN_BOX_AREA_RATIO = {MIN_BOX_AREA_RATIO}")
    app.run(host='0.0.0.0', port=5000, debug=False)