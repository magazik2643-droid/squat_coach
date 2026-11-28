import cv2
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

cap = None
is_running = False

face_cascade = cv2.CascadeClassifier('haarcascades_frontalface_default.xml')

'''
СТАРТ ВИДЕО
'''
def start_video():
    global cap, is_running
    if is_running:
        return

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # запуск камеры

    is_running = True
    btn_start.config(state = tk.DISABLED)
    btn_stop.config(state = tk.NORMAL)

    update_frame()

'''
ОСТАНОВКА ВИДЕО
'''
def stop_video():
    global cap, is_running
    is_running = False
    btn_start.config(state = tk.NORMAL)
    btn_stop.config(state = tk.DISABLED)

    if cap:
        cap.release()
        cap = None

    video_label.config(image = '')

def update_frame():
    global cap
    if not is_running or cap is None:
        return

    ret, frame = cap.read()

    if ret:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor = 1.1, minNeighbors = 5, minSize = (30, 30))
        for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img = Image.fromarray(frame_rgb)
        img_tk = ImageTk.PhotoImage(image = img)
        video_label.imgtk = img_tk
        video_label.configure(image = img_tk)

    root.after(30, update_frame)

def on_closing():
     stop_video()
     root.destroy()

root = tk.Tk()
root.title('Детектор лиц')
root.geometry('700x550')
root.configure(bg='#2b2b2b')

tk.Label(root, text="Нажмите 'Старт' для включения камеры", 
         font=("Arial", 14), fg="white", bg="#2b2b2b").pack(pady=10)

# Место для видео (черный квадрат)
video_label = tk.Label(root, bg="black")
video_label.pack(pady=10, expand=True)

# Кнопки
btn_frame = tk.Frame(root, bg="#2b2b2b")
btn_frame.pack(pady=10)

btn_start = tk.Button(btn_frame, text="▶ Старт", width=10, font=("Arial", 12), 
                      bg="#4CAF50", fg="white", command=start_video)
btn_start.grid(row=0, column=0, padx=10)

btn_stop = tk.Button(btn_frame, text="⏹ Стоп", width=10, font=("Arial", 12), 
                     bg="#f44336", fg="white", command=stop_video, state=tk.DISABLED)
btn_stop.grid(row=0, column=1, padx=10)

btn_exit = tk.Button(btn_frame, text="Выход", width=10, font=("Arial", 12), 
                     bg="#555555", fg="white", command=on_closing)
btn_exit.grid(row=0, column=2, padx=10)

# Обработка закрытия крестиком
root.protocol("WM_DELETE_WINDOW", on_closing)

# Запуск окна
root.mainloop()