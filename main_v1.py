import cv2
import mediapipe as mp
import numpy as np

# Импортируем только живые и актуальные модули Tasks API
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Список связей между точками для ручной отрисовки скелета (индексы MediaPipe Pose)
POSE_CONNECTIONS = [
    # Торс и голова
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Левая рука
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Правая рука
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Левая нога
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Правая нога
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)
]

def calculate_angle(a, b, c):
    """Вычисление угла между тремя точками (b - вершина)"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return int(angle)


# Конфигурация модели
model_path = 'pose_landmarker_full.task' 
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO
)

#cap = cv2.VideoCapture(0)
video_path = "D:/python/приседание/приседание_безЗвука.mp4"
cap = cv2.VideoCapture(video_path)

# Получаем FPS видео для точного расчета времени кадров
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps is None:
    fps = 30.0  # Дефолтное значение, если OpenCV не смог прочитать FPS
frame_duration_ms = 1000.0 / fps

# Переменные для счетчика и логики приседаний
frame_counter = 0
squat_count = 0
stage = "up"       # Текущая фаза: "up" (стоим) или "down" (присели)
feedback = "Good"   # Текст подсказки на экране

with PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        h, w, _ = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Рассчитываем таймстамп строго монотонно на основе номера кадра
        timestamp_ms = int(frame_counter * frame_duration_ms)
        frame_counter += 1

        # Распознавание
        detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if detection_result.pose_landmarks:
            for gesture_landmarks in detection_result.pose_landmarks:
                
                # 1. Создаем список пиксельных координат
                points = {}
                for idx, landmark in enumerate(gesture_landmarks):
                    if landmark.visibility > 0.5:
                        cx, cy = int(landmark.x * w), int(landmark.y * h)
                        points[idx] = (cx, cy)
                
                # ЛОГИКА ОЦЕНКИ ПРИСЕДАНИЙ (Используем левую сторону 23, 25, 27)
                # Если человек повернут правым боком, замените на 24, 26, 28
                if 24 in points and 26 in points and 28 in points:
                    hip = points[24]
                    knee = points[26]
                    ankle = points[28]
                    
                    # Считаем угол в колене
                    angle = calculate_angle(hip, knee, ankle)
                    
                    # Выводим угол рядом с коленом
                    cv2.putText(frame, f"{angle} deg", (knee[0] + 10, knee[1]), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # Алгоритм трекинга фаз и ошибок:
                    if angle < 95:
                        stage = "down"
                        feedback = "Good Depth"
                    elif angle > 160 and stage == "down":
                        stage = "up"
                        squat_count += 1
                    elif angle > 160 and stage == "up" and feedback != "Good Depth":
                        # Если человек присел, но не дошел до нужного угла и уже встал
                        feedback = "Squat Deeper!"
                
                # 2. Рисуем линии (связи скелета)
                for start_idx, end_idx in POSE_CONNECTIONS:
                    if start_idx in points and end_idx in points:
                        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)
                
                # 3. Рисуем сами ключевые точки
                for idx, pt in points.items():
                    cv2.circle(frame, pt, 4, (0, 0, 255), -1)

        # Выводим интерфейс (Счетчик и Ошибки) в верхний угол экрана
        cv2.rectangle(frame, (0, 0), (250, 80), (0, 0, 0), -1) # Черная плашка
        cv2.putText(frame, f"Reps: {squat_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Подсвечиваем ошибку красным, а правильное выполнение — зеленым
        color = (0, 0, 255) if "Deeper" in feedback else (0, 255, 0)
        cv2.putText(frame, f"Status: {feedback}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow('MediaPipe Modern Pose', frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or cv2.waitKey(1) == 27:
            break

cap.release()
cv2.destroyAllWindows()