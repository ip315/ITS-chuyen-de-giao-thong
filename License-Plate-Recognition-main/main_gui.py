import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import cv2
import torch
import function.utils_rotate as utils_rotate
import function.helper as helper
import os
import numpy as np

# Load YOLO models
# Lưu ý: Đảm bảo các file .pt và thư mục yolov5 nằm đúng đường dẫn
yolo_LP_detect = torch.hub.load('yolov5', 'custom', path='model/LP_detector.pt', force_reload=True, source='local')
yolo_license_plate = torch.hub.load('yolov5', 'custom', path='model/LP_ocr.pt', force_reload=True, source='local')
yolo_license_plate.conf = 0.60

def load_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        # Sử dụng numpy để đọc đường dẫn có dấu tiếng Việt
        img_array = np.fromfile(file_path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is not None:
            process_image(img)

def process_image(img):
    plates = yolo_LP_detect(img, size=640)
    list_plates = plates.pandas().xyxy[0].values.tolist()
    list_read_plates = set()

    for plate in list_plates:
        flag = 0
        x, y, x2, y2 = int(plate[0]), int(plate[1]), int(plate[2]), int(plate[3])
        w, h = x2 - x, y2 - y
        crop_img = img[y:y + h, x:x + w]
        cv2.rectangle(img, (x, y), (x + w, y + h), color=(0, 0, 255), thickness=2)
        
        # Thử các góc xoay để nhận diện chính xác nhất
        lp = ""
        for cc in range(0, 2):
            for ct in range(0, 2):
                lp = helper.read_plate(yolo_license_plate, utils_rotate.deskew(crop_img, cc, ct))
                if lp != "unknown":
                    list_read_plates.add(lp)
                    cv2.putText(img, lp, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
                    flag = 1
                    break
            if flag == 1:
                break

    display_image(img)
    # Hiển thị kết quả lên giao diện
    plates_display_label.config(text=f"{', '.join(list_read_plates)}")

def display_image(img):
    target_width, target_height = 640, 480
    h, w, _ = img.shape
    scale = min(target_width/w, target_height/h)
    if scale < 1:
        img = cv2.resize(img, (int(w*scale), int(h*scale)))

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img = ImageTk.PhotoImage(img)
    image_label.config(image=img)
    image_label.image = img

def start_webcam():
    vid = cv2.VideoCapture(0)
    if not vid.isOpened():
        print("Không thể mở Camera")
        return

    while True:
        ret, frame = vid.read()
        if not ret or frame is None:
            break

        plates = yolo_LP_detect(frame, size=640)
        list_plates = plates.pandas().xyxy[0].values.tolist()
        list_read_plates = set()

        for plate in list_plates:
            x, y, x2, y2 = int(plate[0]), int(plate[1]), int(plate[2]), int(plate[3])
            w, h = x2 - x, y2 - y
            crop_img = frame[y:y + h, x:x + w]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color=(0, 0, 255), thickness=2)
            
            # Đồng bộ logic deskew cho Webcam để hiển thị kết quả nhạy hơn
            lp = ""
            found = False
            for cc in range(0, 2):
                for ct in range(0, 2):
                    lp = helper.read_plate(yolo_license_plate, utils_rotate.deskew(crop_img, cc, ct))
                    if lp != "unknown":
                        list_read_plates.add(lp)
                        cv2.putText(frame, lp, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
                        found = True
                        break
                if found: break

        # Cập nhật kết quả lên nhãn đỏ trên giao diện Tkinter
        result_text = ", ".join(list_read_plates)
        plates_display_label.config(text=result_text)

        # Hiển thị khung hình lên cửa sổ OpenCV
        cv2.imshow('Webcam - Nhan Q de thoat', frame)
        
        # QUAN TRỌNG: Cập nhật giao diện Tkinter liên tục
        root.update()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    vid.release()
    cv2.destroyAllWindows()
    # Xóa chữ trên label sau khi tắt webcam (tùy chọn)
    plates_display_label.config(text="")

def exit_program():
    root.destroy()

# Khởi tạo Giao diện (GUI)
root = tk.Tk()
root.title("Phần mềm Nhận diện Biển số Xe")
root.geometry("800x700")

# Các thành phần giao diện
image_label = Label(root)
image_label.pack(pady=10)

upload_button = Button(root, text="Upload Ảnh", command=load_image, width=20, height=2)
upload_button.pack(pady=5)

webcam_button = Button(root, text="Bật Webcam", command=start_webcam, width=20, height=2)
webcam_button.pack(pady=5)

exit_button = Button(root, text="Thoát", command=exit_program, width=20)
exit_button.pack(pady=5)

result_label = Label(root, text="Biển số phát hiện được:", font=("Arial", 14))
result_label.pack(pady=10)

# Đây là nơi kết quả sẽ hiển thị
plates_display_label = Label(root, text="", font=("Arial", 24, "bold"), fg="red")
plates_display_label.pack()

root.mainloop()