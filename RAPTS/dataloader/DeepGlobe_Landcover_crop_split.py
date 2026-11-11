import os
import cv2 as cv
import numpy as np
import random

labeled_train_ratios = [0.01, 0.02, 0.05, 0.10, 0.2, 0.5, 1.0]

CROP_SIZE = 512
SEED = 1234

def crop(INPUT_DIR, OUTPUT_DIR):
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    files = os.listdir(INPUT_DIR)
    files = [i for i in files if i.endswith("_sat.jpg")]
    files = sorted(files)

    files = [
        [
            os.path.join(INPUT_DIR, i),
            os.path.join(INPUT_DIR, i.replace("_sat.jpg", "_mask.png"))
        ]
        for i in files
    ]

    for image_path, label_path in files:
        if not os.path.exists(label_path):
            print("[Warning] mask not found, skip:", label_path)
            continue

        image = cv.imread(image_path, cv.IMREAD_COLOR)
        label = cv.imread(label_path, cv.IMREAD_COLOR)

        if image is None:
            print("[Warning] failed to read image, skip:", image_path)
            continue

        if label is None:
            print("[Warning] failed to read mask, skip:", label_path)
            continue

        cnt = 0
        height, width = image.shape[:2]
        height_num = int(np.ceil(height / CROP_SIZE))
        width_num = int(np.ceil(width / CROP_SIZE))

        print(image_path, width, height, width_num, height_num)

        for h in range(height_num):
            for w in range(width_num):
                h_str = h * CROP_SIZE
                h_end = min((h + 1) * CROP_SIZE, height)
                w_str = w * CROP_SIZE
                w_end = min((w + 1) * CROP_SIZE, width)

                image_cur = image[h_str:h_end, w_str:w_end]
                label_cur = label[h_str:h_end, w_str:w_end]

                cnt += 1

                if h_end - h_str < CROP_SIZE:
                    h_diff = CROP_SIZE - (h_end - h_str)

                    image_pad_h = np.zeros(
                        (h_diff, image_cur.shape[1], image_cur.shape[2]),
                        dtype=np.uint8
                    )
                    label_pad_h = np.zeros(
                        (h_diff, label_cur.shape[1], label_cur.shape[2]),
                        dtype=np.uint8
                    )

                    image_cur = np.concatenate([image_cur, image_pad_h], axis=0)
                    label_cur = np.concatenate([label_cur, label_pad_h], axis=0)

                if w_end - w_str < CROP_SIZE:
                    w_diff = CROP_SIZE - (w_end - w_str)

                    image_pad_w = np.zeros(
                        (image_cur.shape[0], w_diff, image_cur.shape[2]),
                        dtype=np.uint8
                    )
                    label_pad_w = np.zeros(
                        (label_cur.shape[0], w_diff, label_cur.shape[2]),
                        dtype=np.uint8
                    )

                    image_cur = np.concatenate([image_cur, image_pad_w], axis=1)
                    label_cur = np.concatenate([label_cur, label_pad_w], axis=1)

                image_name = os.path.basename(image_path).replace(".jpg", "_" + str(cnt) + ".jpg")
                label_name = os.path.basename(label_path).replace(".png", "_" + str(cnt) + ".png")

                image_path_cur = os.path.join(OUTPUT_DIR, image_name)
                label_path_cur = os.path.join(OUTPUT_DIR, label_name)

                cv.imwrite(image_path_cur, image_cur)
                cv.imwrite(label_path_cur, label_cur)

                print(image_path_cur, image_cur.shape)

def write_list(txt_path, images):
    with open(txt_path, "w") as f:
        for image in images:
            mask = image.replace("_sat_", "_mask_").replace(".jpg", ".png")
            f.write(image + " " + mask + "\n")

def split(OUTPUT_DIR, OUT_DIR):
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)

    images = os.listdir(OUTPUT_DIR)
    images = [i for i in images if i.endswith("_sat_1.jpg") or "_sat_" in i and i.endswith(".jpg")]
    images = [os.path.join(OUTPUT_DIR, i) for i in images]
    images = sorted(images)

    random.shuffle(images)

    images_train = images[:int(0.6 * len(images))]
    images_val = images[int(0.6 * len(images)):int(0.8 * len(images))]
    images_test = images[int(0.8 * len(images)):]

    train_txt = os.path.join(OUT_DIR, "train.txt")
    val_txt = os.path.join(OUT_DIR, "val.txt")
    test_txt = os.path.join(OUT_DIR, "test.txt")

    write_list(train_txt, images_train)
    write_list(val_txt, images_val)
    write_list(test_txt, images_test)

    for labeled_train_ratio in labeled_train_ratios:
        len_labeled_train = int(labeled_train_ratio * len(images_train))

        images_labeled_train = images_train[:len_labeled_train]
        images_unlabeled_train = images_train[len_labeled_train:]

        labeled_train_txt = os.path.join(
            OUT_DIR,
            "train_{:.1f}%_labeled.txt".format(labeled_train_ratio * 100)
        )
        unlabeled_train_txt = os.path.join(
            OUT_DIR,
            "train_{:.1f}%_unlabeled.txt".format(labeled_train_ratio * 100)
        )

        write_list(labeled_train_txt, images_labeled_train)
        write_list(unlabeled_train_txt, images_unlabeled_train)

        print(
            "{:.1f}%".format(labeled_train_ratio * 100),
            "labeled:",
            len(images_labeled_train),
            "unlabeled:",
            len(images_unlabeled_train)
        )

    print("Train:", len(images_train))
    print("Val:", len(images_val))
    print("Test:", len(images_test))

ROOT = "/root/autodl-tmp/pythonProject1/RS-DWL-main"

INPUT_DIR = os.path.join(ROOT, "DeepGlobe/data")
OUTPUT_DIR = os.path.join(ROOT, "DeepGlobe/data_cropped")
OUT_DIR = os.path.join(ROOT, "dataset/DeepGlobe/lists")

if __name__ == "__main__":
    random.seed(SEED)

    crop(INPUT_DIR, OUTPUT_DIR)
    split(OUTPUT_DIR, OUT_DIR)

    print("Done.")