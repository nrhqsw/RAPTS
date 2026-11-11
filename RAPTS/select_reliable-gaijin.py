import os
import cv2
import numpy as np
from collections import defaultdict

# 这是我改进后的第二阶段可靠筛选的

# =========================
# 路径配置
# =========================

ROOT = "/root/autodl-tmp/pythonProject1/RS-DWL-main"

UNLABELED_LIST = os.path.join(
    ROOT,
    "dataset/LoveDA/lists/train_10.0%_unlabeled.txt"
)

PRED10_DIR = os.path.join(
    ROOT,
    "dataset/LoveDA/pseudo/stage0_10.0/epoch5-111"
)

PRED20_DIR = os.path.join(
    ROOT,
    "dataset/LoveDA/pseudo/stage0_10.0/epoch10-111"
)

PRED30_DIR = os.path.join(
    ROOT,
    "dataset/LoveDA/pseudo/stage0_10.0/epoch20-111"
)

PRED40_DIR = os.path.join(
    ROOT,
    "dataset/LoveDA/pseudo/stage0_10.0/epoch40-111"
)

SAVE_RELIABLE_TXT = os.path.join(
    ROOT,
    "dataset/LoveDA/lists/train_10.0%_reliable_gaijin-4----3.txt"
)

SAVE_UNRELIABLE_TXT = os.path.join(
    ROOT,
    "dataset/LoveDA/lists/train_10.0%_unreliable_gaijin-4----3.txt"
)

SAVE_SCORE_TXT = os.path.join(
    ROOT,
    "dataset/LoveDA/lists/train_10.0%_scores_gaijin-4----3.txt"
)

# =========================
# 参数配置
# =========================

# reliable 图片比例
# 0.3 表示 Urban 内部取 30%，Rural 内部取 30%
RELIABLE_RATIO = 0.4

# LoveDA 类别数，类别 id 为 0~7
NUM_CLASSES = 8

# 你的设置里 0 是 ignore
IGNORE_INDEX = 0

# 是否使用加权稳定性分数
USE_WEIGHTED_SCORE = True

# 是否启用 Urban / Rural 分开筛选
USE_DOMAIN_SPLIT = True

# 是否启用类别均衡
USE_CLASS_BALANCE = True

# reliable 名额中有多少比例留给类别均衡补充
# 例如 0.2 表示：
#   80% 按 score 直接选
#   20% 用于补充类别覆盖
CLASS_BALANCE_PORTION = 0.3

# 判断一张图是否包含某类别的像素占比阈值
# 防止几个孤立噪声像素就认为该图包含该类别
CLASS_EXIST_RATIO_THRESH = 0.001

# DWL 阶段是否输出 pseudo path
# 推荐 False：
#   reliable.txt 每行只写 image_path
#
# 如果你的 dataloader 强制要求两列，可以改成 True。
# 但注意：DWL 正常训练不应该把 stage0 pseudo 当 GT 用。
OUTPUT_WITH_PSEUDO_PATH = True

def print_reliable_pixel_distribution(reliable_items):
    class_pixels = {c: 0 for c in range(NUM_CLASSES)}
    total_pixels = 0

    for item in reliable_items:
        mask = read_mask(item["pseudo_path"])

        valid = mask != IGNORE_INDEX
        total_pixels += int(valid.sum())

        for c in range(NUM_CLASSES):
            if c == IGNORE_INDEX:
                continue
            class_pixels[c] += int(np.sum(mask == c))

    print("reliable pseudo pixel distribution:")
    print("total valid pixels:", total_pixels)

    for c in range(NUM_CLASSES):
        if c == IGNORE_INDEX:
            continue

        ratio = class_pixels[c] / max(total_pixels, 1)
        print(f"class {c}: pixels={class_pixels[c]}, ratio={ratio:.6f}")

def read_list(list_path):
    """
    读取无标注图片列表。

    txt 可以是一列：
        image_path

    也可以是两列：
        image_path mask_path

    这里只取第一列 image_path。
    """
    items = []

    with open(list_path, "r") as f:
        for line in f:
            line = line.strip()

            if line == "":
                continue

            parts = line.split()
            img_path = parts[0]
            items.append(img_path)

    return items

def get_domain(img_path):
    """
    判断 LoveDA 图片属于 Urban 还是 Rural。
    """
    img_path = img_path.replace("\\", "/")
    parts = img_path.split("/")

    if "Urban" in parts:
        return "Urban"
    elif "Rural" in parts:
        return "Rural"
    else:
        raise ValueError(f"Cannot find Urban/Rural in img_path: {img_path}")

def get_loveda_rel_mask_path(img_path):
    """
    根据 LoveDA 图片路径生成伪标签相对路径。

    原图路径类似：
        /root/.../LoveDA/Train/Urban/images_png/1732_1.png
        /root/.../LoveDA/Train/Rural/images_png/1732_1.png

    对应伪标签路径：
        Urban/1732_1.png
        Rural/1732_1.png
    """
    img_path = img_path.replace("\\", "/")
    name = os.path.basename(img_path)

    parts = img_path.split("/")

    if "Urban" in parts:
        return os.path.join("Urban", name)
    elif "Rural" in parts:
        return os.path.join("Rural", name)
    else:
        raise ValueError(f"Cannot find Urban/Rural in img_path: {img_path}")

def read_mask(mask_path):
    """
    读取单通道伪标签 mask。
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")

    if len(mask.shape) == 3:
        mask = mask[:, :, 0]

    return mask.astype(np.int64)

def mask_miou(mask_a, mask_b, num_classes=8, ignore_index=0):
    """
    计算两个预测 mask 之间的 mIoU。

    对应 ST++ 里的：
        meanIOU(M_ij, M_iK)

    注意：
    1. ignore_index 的像素不参与计算。
    2. 只在两张图中实际出现过的有效类别上求平均。
    """
    assert mask_a.shape == mask_b.shape, \
        f"shape mismatch: {mask_a.shape} vs {mask_b.shape}"

    if ignore_index is not None:
        valid = (mask_a != ignore_index) & (mask_b != ignore_index)
    else:
        valid = np.ones_like(mask_a, dtype=bool)

    mask_a = mask_a[valid]
    mask_b = mask_b[valid]

    if mask_a.size == 0:
        return 0.0

    classes = np.union1d(np.unique(mask_a), np.unique(mask_b))

    ious = []

    for c in classes:
        if ignore_index is not None and c == ignore_index:
            continue

        if c < 0 or c >= num_classes:
            continue

        a_c = mask_a == c
        b_c = mask_b == c

        inter = np.logical_and(a_c, b_c).sum()
        union = np.logical_or(a_c, b_c).sum()

        if union > 0:
            ious.append(inter / union)

    if len(ious) == 0:
        return 0.0

    return float(np.mean(ious))

def get_predicted_classes(mask, num_classes=8, ignore_index=0):
    """
    根据 epoch40 伪标签判断这张图包含哪些类别。

    注意：
    这里只用于类别均衡筛图。
    不是拿 epoch40 pseudo 当第二阶段训练标签。
    """
    total = mask.size
    classes = []

    for c in range(num_classes):
        if c == ignore_index:
            continue

        ratio = np.sum(mask == c) / max(total, 1)

        if ratio >= CLASS_EXIST_RATIO_THRESH:
            classes.append(c)

    return classes

def check_pseudo_dirs():
    """
    检查 epoch10/20/30/40 下伪标签数量。
    """
    for d in [PRED10_DIR, PRED20_DIR, PRED30_DIR, PRED40_DIR]:
        if not os.path.exists(d):
            raise FileNotFoundError(f"Pseudo dir not found: {d}")

        count = 0

        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith(".png"):
                    count += 1

        print(f"pseudo dir: {d}")
        print(f"png count : {count}")

def select_with_class_balance(items, target_num):
    """
    在一个 domain 内部筛选 reliable images。

    items: list[dict]
        每个 item 包含：
            img_path
            pseudo_path
            score
            domain
            classes

    target_num:
        当前 domain 要选多少 reliable 图片。

    策略：
        1. 先按 score 选 base_num 张。
        2. 剩余 balance_num 张用于类别均衡补充。
    """
    if target_num <= 0:
        return []

    if len(items) <= target_num:
        return items

    items_sorted = sorted(items, key=lambda x: x["score"], reverse=True)

    if not USE_CLASS_BALANCE:
        return items_sorted[:target_num]

    balance_num = int(target_num * CLASS_BALANCE_PORTION)
    base_num = target_num - balance_num

    selected = []
    selected_set = set()

    # =========================
    # 1. 先按 score 选 base_num 张
    # =========================
    for item in items_sorted:
        if len(selected) >= base_num:
            break

        selected.append(item)
        selected_set.add(item["img_path"])

    # =========================
    # 2. 统计当前 selected 类别覆盖
    # =========================
    class_count = defaultdict(int)

    for item in selected:
        for c in item["classes"]:
            class_count[c] += 1

    # =========================
    # 3. 每个类别建立候选列表
    # =========================
    class_to_candidates = defaultdict(list)

    for item in items_sorted:
        if item["img_path"] in selected_set:
            continue

        for c in item["classes"]:
            class_to_candidates[c].append(item)

    # =========================
    # 4. 类别均衡补充
    # =========================
    while len(selected) < target_num:
        available_classes = [
            c for c in range(NUM_CLASSES)
            if c != IGNORE_INDEX and len(class_to_candidates[c]) > 0
        ]

        if len(available_classes) == 0:
            break

        # 优先补 selected 中覆盖最少的类别
        available_classes = sorted(
            available_classes,
            key=lambda c: class_count[c]
        )

        added = False

        for c in available_classes:
            candidates = class_to_candidates[c]

            while len(candidates) > 0:
                item = candidates.pop(0)

                if item["img_path"] in selected_set:
                    continue

                selected.append(item)
                selected_set.add(item["img_path"])

                for cc in item["classes"]:
                    class_count[cc] += 1

                added = True
                break

            if added:
                break

        if not added:
            break

    # =========================
    # 5. 如果还没凑够，用 score 继续补
    # =========================
    if len(selected) < target_num:
        for item in items_sorted:
            if len(selected) >= target_num:
                break

            if item["img_path"] in selected_set:
                continue

            selected.append(item)
            selected_set.add(item["img_path"])

    return selected

def write_selected_txt(save_path, selected_items):
    """
    保存 reliable/unreliable txt。

    推荐 OUTPUT_WITH_PSEUDO_PATH=False：
        image_path

    如果你的代码强制要求两列，设为 True：
        image_path pseudo_path
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w") as f:
        for item in selected_items:
            img_path = item["img_path"]
            pseudo_path = item["pseudo_path"]

            if OUTPUT_WITH_PSEUDO_PATH:
                f.write(f"{img_path} {pseudo_path}\n")
            else:
                f.write(f"{img_path}\n")

def main():
    img_paths = read_list(UNLABELED_LIST)

    print("===================================")
    print("DWL reliable image selection")
    print("===================================")
    print("unlabeled images:", len(img_paths))
    print("ignore index:", IGNORE_INDEX)
    print("num classes:", NUM_CLASSES)
    print("reliable ratio:", RELIABLE_RATIO)
    print("use weighted score:", USE_WEIGHTED_SCORE)
    print("use domain split:", USE_DOMAIN_SPLIT)
    print("use class balance:", USE_CLASS_BALANCE)
    print("class balance portion:", CLASS_BALANCE_PORTION)
    print("output with pseudo path:", OUTPUT_WITH_PSEUDO_PATH)
    print("using epochs: 5 / 10 / 20 / 30")
    print("===================================")

    check_pseudo_dirs()

    all_items = []

    for idx, img_path in enumerate(img_paths):
        rel_name = get_loveda_rel_mask_path(img_path)

        pred10_path = os.path.join(PRED10_DIR, rel_name)
        pred20_path = os.path.join(PRED20_DIR, rel_name)
        pred30_path = os.path.join(PRED30_DIR, rel_name)
        pred40_path = os.path.join(PRED40_DIR, rel_name)

        if not os.path.exists(pred10_path):
            raise FileNotFoundError(
                f"Missing epoch10 pseudo mask:\n"
                f"img_path: {img_path}\n"
                f"expected: {pred10_path}"
            )

        if not os.path.exists(pred20_path):
            raise FileNotFoundError(
                f"Missing epoch20 pseudo mask:\n"
                f"img_path: {img_path}\n"
                f"expected: {pred20_path}"
            )

        if not os.path.exists(pred30_path):
            raise FileNotFoundError(
                f"Missing epoch30 pseudo mask:\n"
                f"img_path: {img_path}\n"
                f"expected: {pred30_path}"
            )

        if not os.path.exists(pred40_path):
            raise FileNotFoundError(
                f"Missing epoch40 pseudo mask:\n"
                f"img_path: {img_path}\n"
                f"expected: {pred40_path}"
            )

        m10 = read_mask(pred10_path)
        m20 = read_mask(pred20_path)
        m30 = read_mask(pred30_path)
        m40 = read_mask(pred40_path)

        if not (m10.shape == m20.shape == m30.shape == m40.shape):
            raise ValueError(
                f"Shape mismatch:\n"
                f"{pred10_path}: {m10.shape}\n"
                f"{pred20_path}: {m20.shape}\n"
                f"{pred30_path}: {m30.shape}\n"
                f"{pred40_path}: {m40.shape}"
            )

        # =========================
        # 四阶段一致性分数
        # =========================

        score_10_20 = mask_miou(
            m10,
            m20,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        score_20_30 = mask_miou(
            m20,
            m30,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        score_10_40 = mask_miou(
            m10,
            m40,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        score_30_40 = mask_miou(
            m30,
            m40,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        if USE_WEIGHTED_SCORE:
            score = (
                0.20 * score_10_20 +
                0.20 * score_20_30 +
                0.30 * score_10_40 +
                0.30 * score_30_40
            )
        else:
            score = (
                score_10_20 +
                score_20_30 +
                score_10_40 +
                score_30_40
            ) / 4.0

        domain = get_domain(img_path)

        classes = get_predicted_classes(
            m40,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        item = {
            "img_path": img_path,
            "pseudo_path": pred40_path,
            "domain": domain,
            "score": score,
            "score_10_20": score_10_20,
            "score_20_30": score_20_30,
            "score_10_40": score_10_40,
            "score_30_40": score_30_40,
            "classes": classes,
        }

        all_items.append(item)

        if (idx + 1) % 500 == 0:
            print(f"processed {idx + 1}/{len(img_paths)}")

    print("finished scoring.")

    # =========================
    # reliable / unreliable 选择
    # =========================

    if USE_DOMAIN_SPLIT:
        urban_items = [x for x in all_items if x["domain"] == "Urban"]
        rural_items = [x for x in all_items if x["domain"] == "Rural"]

        urban_num = int(len(urban_items) * RELIABLE_RATIO)
        rural_num = int(len(rural_items) * RELIABLE_RATIO)

        urban_num = max(urban_num, 1) if len(urban_items) > 0 else 0
        rural_num = max(rural_num, 1) if len(rural_items) > 0 else 0

        urban_reliable = select_with_class_balance(urban_items, urban_num)
        rural_reliable = select_with_class_balance(rural_items, rural_num)

        reliable_items = urban_reliable + rural_reliable

    else:
        reliable_num = int(len(all_items) * RELIABLE_RATIO)
        reliable_num = max(reliable_num, 1)

        reliable_items = select_with_class_balance(all_items, reliable_num)

    reliable_set = set([x["img_path"] for x in reliable_items])

    unreliable_items = [
        x for x in all_items
        if x["img_path"] not in reliable_set
    ]

    # 按 score 排一下，方便查看
    reliable_items = sorted(reliable_items, key=lambda x: x["score"], reverse=True)
    unreliable_items = sorted(unreliable_items, key=lambda x: x["score"], reverse=True)

    # =========================
    # 保存 txt
    # =========================

    write_selected_txt(SAVE_RELIABLE_TXT, reliable_items)
    write_selected_txt(SAVE_UNRELIABLE_TXT, unreliable_items)

    # 保存所有图片的稳定性分数
    all_items_sorted = sorted(all_items, key=lambda x: x["score"], reverse=True)

    with open(SAVE_SCORE_TXT, "w") as f:
        for item in all_items_sorted:
            img_path = item["img_path"]
            domain = item["domain"]
            score = item["score"]
            s1020 = item["score_10_20"]
            s2030 = item["score_20_30"]
            s1040 = item["score_10_40"]
            s3040 = item["score_30_40"]
            classes = ",".join([str(c) for c in item["classes"]])

            f.write(
                f"{img_path} "
                f"{score:.6f} "
                f"{s1020:.6f} "
                f"{s2030:.6f} "
                f"{s1040:.6f} "
                f"{s3040:.6f} "
                f"{domain} "
                f"{classes}\n"
            )

    # =========================
    # 打印统计信息
    # =========================

    print("===================================")
    print("Selection result:")
    print("===================================")
    print("total unlabeled:", len(all_items))
    print("reliable:", len(reliable_items))
    print("unreliable:", len(unreliable_items))
    print("actual reliable ratio:", len(reliable_items) / max(len(all_items), 1))

    if len(reliable_items) > 0:
        print("best reliable score:", reliable_items[0]["score"])
        print("last reliable score:", reliable_items[-1]["score"])

    if len(unreliable_items) > 0:
        print("first unreliable score:", unreliable_items[0]["score"])
        print("worst unreliable score:", unreliable_items[-1]["score"])

    print("saved reliable txt:", SAVE_RELIABLE_TXT)
    print("saved unreliable txt:", SAVE_UNRELIABLE_TXT)
    print("saved score txt:", SAVE_SCORE_TXT)
    print("===================================")

    # domain 统计
    reliable_urban = sum([1 for x in reliable_items if x["domain"] == "Urban"])
    reliable_rural = sum([1 for x in reliable_items if x["domain"] == "Rural"])

    unreliable_urban = sum([1 for x in unreliable_items if x["domain"] == "Urban"])
    unreliable_rural = sum([1 for x in unreliable_items if x["domain"] == "Rural"])

    print("domain statistics:")
    print("reliable Urban:", reliable_urban)
    print("reliable Rural:", reliable_rural)
    print("unreliable Urban:", unreliable_urban)
    print("unreliable Rural:", unreliable_rural)

    # 类别覆盖统计
    class_img_count = defaultdict(int)

    for item in reliable_items:
        for c in item["classes"]:
            class_img_count[c] += 1

    print("reliable class image count:")
    for c in range(NUM_CLASSES):
        if c == IGNORE_INDEX:
            continue
        print(f"class {c}: {class_img_count[c]}")

    # 新增：统计 reliable 伪标签里的像素级类别分布
    print_reliable_pixel_distribution(reliable_items)

    print("===================================")

if __name__ == "__main__":
    main()