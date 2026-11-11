import cv2
import numpy as np
import os

# DeepGlobe_Landcover label projection
color_to_gray_mapping = {
    (0, 255, 255):   0,   # urban_land
    (255, 255, 0):   1,   # agriculture_land
    (255, 0, 255):   2,   # rangeland
    (0, 255, 0):     3,   # forest_land
    (0, 0, 255):     4,   # water
    (255, 255, 255): 5,   # barren_land
    (0, 0, 0):       6,   # unknown
}

def label_transform(label_path):
    color_label_image = cv2.imread(label_path)

    if color_label_image is None:
        print("[Warning] failed to read:", label_path)
        return None

    color_label_array = color_label_image[..., ::-1]  # BGR to RGB
    gray_label_array = np.zeros(color_label_array.shape[:2], dtype=np.uint8)

    for color, gray_value in color_to_gray_mapping.items():
        mask = np.all(color_label_array == color, axis=-1)
        gray_label_array[mask] = gray_value

    return gray_label_array

label_dir = '/root/autodl-tmp/pythonProject1/RS-DWL-main/DeepGlobe/data_cropped'

for root, dirs, labels in os.walk(label_dir):
    for label in labels:
        if 'mask' in label and label.endswith('.png'):
            label_path = os.path.join(root, label)
            print("label_path:", label_path)

            gray_label = label_transform(label_path)

            if gray_label is not None:
                cv2.imwrite(label_path, gray_label)