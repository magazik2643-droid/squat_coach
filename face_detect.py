import cv2

# загрузка обученного классификатора для поиска лиц (хаар)
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# проверка, что модель загрузилась
if face_cascade.empty():
    print('Ошибка загрузки модуля')
    exit()

# открытие видеопотока
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print('Ошибка открытия камеры')
    exit()

print('камера открыта. Нажмите Q для выхода')

while True:
    ret, frame = cap.read() # чтение кадра
    if not ret:
        print('не удалось получить кадр')
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # перевод в серые оттенки

    # поиск лица в кадре
    # scaleFactor и minNeighbors используются для настройки чувствительности
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor = 1.1,
        minNeighbors = 5,
        minSize = (30, 30)
    )

    # зеленая рамка вокруг лица
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # добваление текста под рамкой
        cv2.putText(frame, 'Лицо', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow('Face detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()