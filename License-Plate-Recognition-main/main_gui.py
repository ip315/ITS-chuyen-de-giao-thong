import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import cv2
import torch
import function.utils_rotate as utils_rotate
import function.helper as helper
import os

# Load YOLO models
yolo_LP_detect = torch.hub.load('yolov5', 'custom', path='model/LP_detector.pt', force_reload=True, source='local')
yolo_license_plate = torch.hub.load('yolov5', 'custom', path='model/LP_ocr.pt', force_reload=True, source='local')
yolo_license_plate.conf = 0.60

def load_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        img = cv2.imread(file_path)
        process_image(img)

def process_image(img):
    plates = yolo_LP_detect(img, size=640)
    list_plates = plates.pandas().xyxy[0].values.tolist()
    list_read_plates = set()

    for plate in list_plates:
        x = int(plate[0])  # xmin
        y = int(plate[1])  # ymin
        w = int(plate[2] - plate[0])  # xmax - xmin
        h = int(plate[3] - plate[1])  # ymax - ymin
        crop_img = img[y:y + h, x:x + w]
        cv2.rectangle(img, (x, y), (x + w, y + h), color=(0, 0, 255), thickness=2)
        lp = helper.read_plate(yolo_license_plate, crop_img)
        if lp != "unknown":
            list_read_plates.add(lp)
            cv2.putText(img, lp, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

    display_image(img)
    result_label.config(text=f"Detected Plates: {', '.join(list_read_plates)}")

def display_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img = ImageTk.PhotoImage(img)
    image_label.config(image=img)
    image_label.image = img

def start_webcam():
    vid = cv2.VideoCapture(0)
    while True:
        ret, frame = vid.read()
        if not ret or frame is None:
            print("Error: Unable to read frame from camera. Please check your camera connection.")
            break

        plates = yolo_LP_detect(frame, size=640)
        list_plates = plates.pandas().xyxy[0].values.tolist()
        list_read_plates = set()

        for plate in list_plates:
            x = int(plate[0])  # xmin
            y = int(plate[1])  # ymin
            w = int(plate[2] - plate[0])  # xmax - xmin
            h = int(plate[3] - plate[1])  # ymax - ymin
            crop_img = frame[y:y + h, x:x + w]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color=(0, 0, 255), thickness=2)
            lp = helper.read_plate(yolo_license_plate, crop_img)
            if lp != "unknown":
                list_read_plates.add(lp)
                cv2.putText(frame, lp, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        cv2.imshow('Webcam', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    vid.release()
    cv2.destroyAllWindows()

def exit_program():
    root.destroy()

# Create GUI
root = tk.Tk()
root.title("License Plate Recognition")
root.geometry("800x600")

# UI Elements
image_label = Label(root)
image_label.pack()

upload_button = Button(root, text="Upload Image", command=load_image)
upload_button.pack()

webcam_button = Button(root, text="Start Webcam", command=start_webcam)
webcam_button.pack()

exit_button = Button(root, text="Exit", command=exit_program)
exit_button.pack()

result_label = Label(root, text="Detected Plates: ", font=("Arial", 14))
result_label.pack()

# Run the application
root.mainloop()