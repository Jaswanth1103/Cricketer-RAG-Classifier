import joblib
import json
import os
import numpy as np
import base64
import cv2
from wavelet import w2d  

__class_name_to_number = {}
__class_number_to_name = {}
__model = None

def classify_image(image_base64_data, file_path=None):
    imgs = get_cropped_image_if_2_eyes(file_path, image_base64_data)

    if len(imgs) == 0:
        return [{"error": "No face with 2 eyes detected"}]

    result = []
    for img in imgs:
        scalled_raw_img = cv2.resize(img, (64, 64))
        img_har = w2d(img, 'db1', 5)
        scalled_img_har = cv2.resize(img_har, (64, 64))
        
        combined_img = np.vstack((
            scalled_raw_img.reshape(64*64*3, 1),
            scalled_img_har.reshape(64*64, 1)
        ))

        len_image_array = 64*64*3 + 64*64
        final = combined_img.reshape(1, len_image_array).astype(float)

        result.append({
            'class': class_number_to_name(__model.predict(final)[0]),
            'class_probability': np.around(__model.predict_proba(final) * 100, 2).tolist()[0],
            'class_dictionary': __class_name_to_number
        })

    return result


def class_number_to_name(class_num):
    return __class_number_to_name[class_num]


def load_saved_artifacts():
    print("loading saved artifacts...start")
    global __class_name_to_number
    global __class_number_to_name
    global __model

    base_dir = os.path.dirname(os.path.abspath(__file__))
    class_dict_path = os.path.join(base_dir, "artifacts", "class_dictionary.json")
    with open(class_dict_path, "r") as f:
        __class_name_to_number = json.load(f)
        __class_number_to_name = {v: k for k, v in __class_name_to_number.items()}
        
    model_path = os.path.join(base_dir, "artifacts", "resaved_model.pkl")
    np_load_old = np.load
    np.load = lambda *a, **k: np_load_old(*a, allow_pickle=True, **k)
    __model = joblib.load(model_path)
    np.load = np_load_old
    print("Model loaded successfully!")


def get_cv2_image_from_base64_string(b64str):
    if "," in b64str:
        b64str = b64str.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(b64str), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def get_cropped_image_if_2_eyes(image_path, image_base64_data):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    if image_path:
        img = cv2.imread(image_path)
    else:
        img = get_cv2_image_from_base64_string(image_base64_data)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    cropped_faces = []
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = img[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        if len(eyes) >= 2:
            cropped_faces.append(roi_color)
    return cropped_faces
