import os
import cv2
import numpy as np
from collections import defaultdict

# DeepGlobe 第二阶段可靠筛选脚本
# 基本逻辑保持 LoveDA 版不变

# =========================
# 路径配置
# =========================

ROOT = "/root/autodl-tmp/pythonProject1/RS-DWL-main"

UNLABELED_LIST = os.path.join(
    ROOT,
    "dataset/DeepGlobe_Landcover/lists/train_5.0%_unlabeled.txt"
)

PRED5_DIR = os.path.join(
    ROOT,
    "dataset/DeepGlobe/pseudo/stage0_5.0/epoch10-101"
)

PRED10_DIR = os.path.join(
    ROOT,
    "dataset/DeepGlobe/pseudo/stage0_5.0/epoch20-101"
)

PRED20_DIR = os.path.join(
    ROOT,
    "dataset/DeepGlobe/pseudo/stage0_5.0/epoch30-101"
)

PRED40_DIR = os.path.join(
    ROOT,
    "dataset/DeepGlobe/pseudo/stage0_5.0/epoch60-101"
)

SAVE_RELIABLE_TXT = os.path.join(
    ROOT,
    "dataset/DeepGlobe_Landcover/lists/train_5.0%_reliable_gaijin-4----1.txt"
)

SAVE_UNRELIABLE_TXT = os.path.join(
    ROOT,
    "dataset/DeepGlobe_Landcover/lists/train_5.0%_unreliable_gaijin-4----1.txt"
)

SAVE_SCORE_TXT = os.path.join(
    ROOT,
    "dataset/DeepGlobe_Landcover/lists/train_5.0%_scores_gaijin-4----1.txt"
)

# =========================
# 参数配置
# =========================

# reliable 图片比例
RELIABLE_RATIO = 0.4

# 按你的 DeepGlobe_Landcover 参数：
# --num-classes 7
NUM_CLASSES = 7

# 按你的 DeepGlobe_Landcover 参数：
# --ignore-index 6
IGNORE_INDEX = 6

# 是否使用加权稳定性分数
USE_WEIGHTED_SCORE = True

# DeepGlobe 没有 LoveDA 的 Urban/Rural 结构，默认关闭 domain split
USE_DOMAIN_SPLIT = False

# 是否启用类别均衡
USE_CLASS_BALANCE = True

# reliable 名额中有多少比例留给类别均衡补充
CLASS_BALANCE_PORTION = 0.3

# 判断一张图是否包含某类别的像素占比阈值
CLASS_EXIST_RATIO_THRESH = 0.001

# 是否输出 pseudo path
# True:
#   image_path pseudo_path
# False:
#   image_path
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
    DeepGlobe 默认不区分 Urban/Rural。
    保留这个函数是为了尽量不改原始筛选逻辑结构。
    """
    return "DeepGlobe"

def get_deepglobe_rel_mask_path(img_path):
    """
    根据 DeepGlobe 图片路径生成伪标签相对路径。

    输入:
        xxx_sat_22.jpg

    输出:
        xxx_mask_22.png

    注意:
        伪标签必须保存为 png，不能保存为 jpg。
    """
    img_path = img_path.replace("\\", "/")
    name = os.path.basename(img_path)

    if "_sat" in name:
        mask_name = name.replace("_sat", "_mask")
    elif "_image" in name:
        mask_name = name.replace("_image", "_mask")
    elif "image" in name:
        mask_name = name.replace("image", "mask")
    else:
        mask_name = name

    root, _ = os.path.splitext(mask_name)
    return root + ".png"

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

def mask_miou(mask_a, mask_b, num_classes=7, ignore_index=6):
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

def get_predicted_classes(mask, num_classes=7, ignore_index=6):
    """
    根据 epoch40 伪标签判断这张图包含哪些类别。

    这里只用于类别均衡筛图。
    不是拿 epoch40 pseudo 当第二阶段训练标签。
    """
    total = mask.size
    classes = []

    for c in range(num_classes):
        if ignore_index is not None and c == ignore_index:
            continue

        ratio = np.sum(mask == c) / max(total, 1)

        if ratio >= CLASS_EXIST_RATIO_THRESH:
            classes.append(c)

    return classes

def check_pseudo_dirs():
    """
    检查 epoch5/10/20/40 下伪标签数量。
    """
    for d in [PRED5_DIR, PRED10_DIR, PRED20_DIR, PRED40_DIR]:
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
    筛选 reliable images。

    items: list[dict]
        每个 item 包含：
            img_path
            pseudo_path
            score
            domain
            classes

    target_num:
        要选多少 reliable 图片。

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

    OUTPUT_WITH_PSEUDO_PATH=False:
        image_path

    OUTPUT_WITH_PSEUDO_PATH=True:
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
    print("DWL reliable image selection for DeepGlobe")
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
    print("using epochs: 5 / 10 / 20 / 40")
    print("===================================")

    check_pseudo_dirs()

    all_items = []

    for idx, img_path in enumerate(img_paths):
        rel_name = get_deepglobe_rel_mask_path(img_path)

        pred5_path = os.path.join(PRED5_DIR, rel_name)
        pred10_path = os.path.join(PRED10_DIR, rel_name)
        pred20_path = os.path.join(PRED20_DIR, rel_name)
        pred40_path = os.path.join(PRED40_DIR, rel_name)

        if not os.path.exists(pred5_path):
            raise FileNotFoundError(
                f"Missing epoch5 pseudo mask:\n"
                f"img_path: {img_path}\n"
                f"expected: {pred5_path}"
            )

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

        if not os.path.exists(pred40_path):
            raise FileNotFoundError(
                f"Missing epoch40 pseudo mask:\n"
                f"img_path: {img_path}\n"
                f"expected: {pred40_path}"
            )

        m5 = read_mask(pred5_path)
        m10 = read_mask(pred10_path)
        m20 = read_mask(pred20_path)
        m40 = read_mask(pred40_path)

        if not (m5.shape == m10.shape == m20.shape == m40.shape):
            raise ValueError(
                f"Shape mismatch:\n"
                f"{pred5_path}: {m5.shape}\n"
                f"{pred10_path}: {m10.shape}\n"
                f"{pred20_path}: {m20.shape}\n"
                f"{pred40_path}: {m40.shape}"
            )

        # =========================
        # 四阶段一致性分数
        # =========================

        score_5_10 = mask_miou(
            m5,
            m10,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        score_10_20 = mask_miou(
            m10,
            m20,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        score_5_40 = mask_miou(
            m5,
            m40,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        score_20_40 = mask_miou(
            m20,
            m40,
            num_classes=NUM_CLASSES,
            ignore_index=IGNORE_INDEX
        )

        if USE_WEIGHTED_SCORE:
            score = (
                0.20 * score_5_10 +
                0.20 * score_10_20 +
                0.30 * score_5_40 +
                0.30 * score_20_40
            )
        else:
            score = (
                score_5_10 +
                score_10_20 +
                score_5_40 +
                score_20_40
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
            "score_5_10": score_5_10,
            "score_10_20": score_10_20,
            "score_5_40": score_5_40,
            "score_20_40": score_20_40,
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
        domain_to_items = defaultdict(list)

        for item in all_items:
            domain_to_items[item["domain"]].append(item)

        reliable_items = []

        for domain, domain_items in domain_to_items.items():
            domain_num = int(len(domain_items) * RELIABLE_RATIO)
            domain_num = max(domain_num, 1) if len(domain_items) > 0 else 0

            domain_reliable = select_with_class_balance(domain_items, domain_num)
            reliable_items.extend(domain_reliable)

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
            s0510 = item["score_5_10"]
            s1020 = item["score_10_20"]
            s0540 = item["score_5_40"]
            s2040 = item["score_20_40"]
            classes = ",".join([str(c) for c in item["classes"]])

            f.write(
                f"{img_path} "
                f"{score:.6f} "
                f"{s0510:.6f} "
                f"{s1020:.6f} "
                f"{s0540:.6f} "
                f"{s2040:.6f} "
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
    domain_reliable_count = defaultdict(int)
    domain_unreliable_count = defaultdict(int)

    for item in reliable_items:
        domain_reliable_count[item["domain"]] += 1

    for item in unreliable_items:
        domain_unreliable_count[item["domain"]] += 1

    print("domain statistics:")
    all_domains = sorted(
        set(list(domain_reliable_count.keys()) + list(domain_unreliable_count.keys()))
    )

    for domain in all_domains:
        print(f"reliable {domain}:", domain_reliable_count[domain])
        print(f"unreliable {domain}:", domain_unreliable_count[domain])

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

    # 统计 reliable 伪标签里的像素级类别分布
    print_reliable_pixel_distribution(reliable_items)

    print("===================================")

if __name__ == "__main__":
    main()