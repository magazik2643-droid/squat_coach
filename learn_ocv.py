import cv2

img = cv2.imread('test.jpg') # загрузка изображения

'''
открытие изображения
'''
if img is None:
    print('ошибка')
else:
    cv2.imshow('ocv window', img) # показывает изображение в окне
    cv2.waitKey(0) # ожидание нажатия любой клавиши (0 - бесконечное ожидание)
    cv2.destroyAllWindows() # закрытие всех окон


'''
изменения изображения для обработки
'''
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # перевод в оттенки серого для анализа изображения

blurred = cv2.GaussianBlur(gray, (5, 5), 0) # размытие (убирает шум, помогает при поиске границ)

edges = cv2.Canny(blurred, 100, 200) # поиск границ (алгоритм Canny)
0
cv2.imshow('Original', img) # вывод оригинального изображения
cv2.imshow('Edges', edges) # вывод измененного изображения
cv2.waitKey(0)
cv2.destroyAllWindows()

'''
работа с видео
'''
cap = cv2.VideoCapture(0) # открытие видео в переменную

while True:
    ret, frame = cap.read() # чтение кадра

    if not ret:
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # создание серого фильтра
    cv2.imshow('Webcam (Press Q to quit)', gray_frame) # вывод изображения с применением gray_frame

    if cv2.waitKey(1) & 0xFF == ord('q'): # при нажатии Q окно закрывается
        break

cap.release()
cv2.destroyAllWindows()