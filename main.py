import cv2
import numpy as np
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog
import ctypes

# ---------------- MODEL ----------------
model = YOLO("yolov8s.pt")  # better accuracy than nano
model.fuse()

classNames = model.names

# Only detect useful objects (reduce wrong detections)
allowed_classes = ["person", "laptop", "bottle", "chair", "tv", "mouse", "keyboard"]

# ---------------- SCREEN SIZE ----------------
user32 = ctypes.windll.user32
screen_width = user32.GetSystemMetrics(0)
screen_height = user32.GetSystemMetrics(1)

# ---------------- LOADING ----------------
def show_loading():
    loading = tk.Toplevel(root)
    loading.title("Processing")
    loading.geometry("250x100")
    loading.configure(bg="#1e293b")

    tk.Label(loading, text="⏳ Processing...",
             fg="white", bg="#1e293b",
             font=("Segoe UI", 12)).pack(expand=True)

    root.update()
    return loading

# ---------------- IMAGE DETECTION ----------------
def run_image_detection(path):
    loading = show_loading()

    img = cv2.imread(path)
    results = model(img, imgsz=640, conf=0.5, verbose=False)

    class_counts = {}

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < 0.5:
                continue

            cls = int(box.cls[0])
            label_name = classNames[cls]

            if label_name not in allowed_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            class_counts[label_name] = class_counts.get(label_name, 0) + 1

            label = f"{label_name} {conf:.2f}"

            cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(img, label,
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

    loading.destroy()

    cv2.namedWindow("Image Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Image Detection", screen_width, screen_height)

    cv2.imshow("Image Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ---------------- VIDEO / CAMERA ----------------
def run_detection(source):
    loading = show_loading()
    cap = cv2.VideoCapture(source)
    loading.destroy()

    cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Detection", screen_width, screen_height)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ---------------- FAST PROCESSING ----------------
        small_frame = cv2.resize(frame, (640, 480))
        results = model(small_frame, imgsz=640, conf=0.5, verbose=False)

        scale_x = screen_width / 640
        scale_y = screen_height / 480

        class_counts = {}

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.5:
                    continue

                cls = int(box.cls[0])
                label_name = classNames[cls]

                if label_name not in allowed_classes:
                    continue

                x1, y1, x2, y2 = box.xyxy[0]

                # Scale coordinates
                x1 = int(x1 * scale_x)
                y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x)
                y2 = int(y2 * scale_y)

                class_counts[label_name] = class_counts.get(label_name, 0) + 1

                label = f"{label_name} {conf:.2f}"

                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, label,
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0,255,0), 2)

        # ---------------- OBJECT COUNTER ----------------
        y_offset = 30
        for label, count in class_counts.items():
            cv2.putText(frame, f"{label}: {count}",
                        (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0,255,255), 2)
            y_offset += 30

        cv2.imshow("Detection", frame)

        key = cv2.waitKey(1)

        # Fullscreen toggle
        if key == ord('f'):
            cv2.setWindowProperty("Detection", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        if key == ord('n'):
            cv2.setWindowProperty("Detection", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

        # Exit
        if key == 27 or cv2.getWindowProperty("Detection", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- BUTTONS ----------------
def use_webcam():
    run_detection(0)

def upload_video():
    path = filedialog.askopenfilename()
    if path:
        run_detection(path)

def upload_image():
    path = filedialog.askopenfilename()
    if path:
        run_image_detection(path)

# ---------------- UI ----------------
root = tk.Tk()
root.title("AI Object Detection")
root.geometry("500x420")
root.configure(bg="#0f172a")
root.resizable(True, True)

frame = tk.Frame(root, bg="#1e293b")
frame.place(relx=0.5, rely=0.5, anchor="center")

title = tk.Label(frame,
                 text="🤖 AI Object Detection",
                 font=("Segoe UI", 18, "bold"),
                 fg="white",
                 bg="#1e293b")
title.pack(pady=15)

subtitle = tk.Label(frame,
                    text="Select input source",
                    font=("Segoe UI", 10),
                    fg="#94a3b8",
                    bg="#1e293b")
subtitle.pack(pady=5)

def on_enter(e):
    e.widget['bg'] = "#2563eb"

def on_leave(e):
    e.widget['bg'] = "#3b82f6"

def create_button(text, command):
    btn = tk.Button(frame,
                    text=text,
                    command=command,
                    font=("Segoe UI", 12),
                    bg="#3b82f6",
                    fg="white",
                    width=25,
                    relief="flat",
                    cursor="hand2")
    btn.pack(pady=10)
    btn.bind("<Enter>", on_enter)
    btn.bind("<Leave>", on_leave)

create_button("📷 Use Webcam", use_webcam)
create_button("🎥 Upload Video", upload_video)
create_button("🖼 Upload Image", upload_image)

tk.Label(frame,
         text="ESC = Exit | F = Fullscreen | N = Normal",
         font=("Segoe UI", 8),
         fg="#64748b",
         bg="#1e293b").pack(pady=10)

root.mainloop()