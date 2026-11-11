import os
import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms
from models import CreateModel

# =========================================================
# 1. 路径配置
# =========================================================

# 你的 LoveDA 真实数据根目录
DATA_ROOT = '/root/autodl-tmp/pythonProject1/RS-DWL-main/LoveDA'

# lists 目录
LIST_DIR = '/root/autodl-tmp/pythonProject1/RS-DWL-main/dataset/LoveDA/lists'

# 原始有标签 txt
LABELED_TXT = os.path.join(LIST_DIR, 'train_5.0%_labeled.txt')

# 已经筛好的 reliable txt
RELIABLE_TXT = os.path.join(LIST_DIR, 'train_5.0%_reliable_gaijin-4----1.txt')

# 输出：第三阶段新的有标签 txt
MERGED_TXT = os.path.join(
    LIST_DIR,
    'train_5%_merged_labeled-gaijin——120-97-xiaor-wuyuzhi-Ture.txt'
)

# 第二阶段 reliable DWL 训练得到的 best 权重
STAGE1_CKPT = '/root/autodl-tmp/pythonProject1/RS-DWL-main/checkpoints/SegFormer/DWL_STPP_stage1_reliable/20260614_211032/LoveDA_5.0_0.5_best.pth'

# 伪标签保存目录
PSEUDO_ROOT = '/root/autodl-tmp/pythonProject1/RS-DWL-main/LoveDA/pseudo_stage1_5.0-reliable_gaijin——120-97-xiaor-wuyuzhi-Ture'

MODEL_NAME = 'SegFormer'
NUM_CLASSES = 8

# LoveDA 通常 0 是 ignore
IGNORE_INDEX = 0

# =========================================================
# 基础置信度阈值
# 如果某个类别没有单独设置，就退回到这个阈值
# =========================================================
CONFIDENCE_THR = 0.00

# 这些阈值只用于统计，不直接影响最终保存
THR_LIST = [0.80, 0.85, 0.90, 0.95, 0.97, 0.98]

# =========================================================
# TTA 配置
# =========================================================
USE_FLIP_TTA = True
TTA_SCALES = [0.75, 1.0, 1.25]

# =========================================================
# 多尺度一致性过滤
# =========================================================
USE_MULTI_SCALE_CONSISTENCY = True

# 'all': 所有尺度预测类别必须一致
# 'majority': 多数尺度预测类别一致即可
SCALE_CONSISTENCY_MODE = 'all'

# =========================================================
# 类别自适应阈值
# =========================================================
USE_CLASS_ADAPTIVE_THR = False

CLASS_CONF_THR = {
    1: 0.00,  # background
    2: 0.00,  # building
    3: 0.00,  # road
    4: 0.00,  # water
    5: 0.00,  # barren
    6: 0.00,  # forest
    7: 0.00,  # agriculture
}

# =========================================================
# 有效伪标签像素比例过滤
# =========================================================
MIN_VALID_RATIO = 0.00

# =========================================================
# 边界 ignore
# 这版默认不开
# =========================================================
USE_BOUNDARY_IGNORE = False
BOUNDARY_IGNORE_RADIUS = 1

# =========================================================
# 真实 labeled 重复次数
# =========================================================
REAL_LABEL_REPEAT = 1

CLASS_START = 1 if IGNORE_INDEX == 0 else 0

CLASS_NAMES = {
    0: 'ignore',
    1: 'background',
    2: 'building',
    3: 'road',
    4: 'water',
    5: 'barren',
    6: 'forest',
    7: 'agriculture',
}

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.benchmark = True

# =========================================================
# 2. txt 读写
# =========================================================

def read_txt(txt_path):
    data = []

    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()

            if line == '':
                continue

            items = line.split()
            img_path = items[0]
            mask_path = items[1] if len(items) > 1 else ''

            data.append((img_path, mask_path))

    return data

def write_txt(data, txt_path):
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)

    with open(txt_path, 'w') as f:
        for img_path, mask_path in data:
            f.write(img_path + ' ' + mask_path + '\n')

def to_abs_path(path):
    """
    你的 txt 现在是绝对路径，所以一般直接返回。
    如果以后遇到相对路径，也能自动拼到 DATA_ROOT。
    """
    if path is None or path == '':
        return ''

    if os.path.isabs(path):
        return path

    return os.path.join(DATA_ROOT, path)

def keep_path_style(path):
    """
    因为你的 labeled txt 是绝对路径，
    所以 merged txt 也统一写绝对路径。
    """
    return to_abs_path(path)

# =========================================================
# 3. 伪标签保存路径
# =========================================================

def get_domain_from_path(img_path):
    p = img_path.replace('\\', '/')

    if '/Rural/' in p or 'Rural/' in p:
        return 'Rural'
    elif '/Urban/' in p or 'Urban/' in p:
        return 'Urban'
    else:
        return 'Unknown'

def get_pseudo_save_path(img_path):
    """
    保存成：
        /root/.../LoveDA/pseudo_xxx/Rural/xxx.png
        /root/.../LoveDA/pseudo_xxx/Urban/xxx.png
    """
    domain = get_domain_from_path(img_path)
    filename = os.path.basename(img_path)

    save_dir = os.path.join(PSEUDO_ROOT, domain)
    os.makedirs(save_dir, exist_ok=True)

    return os.path.join(save_dir, filename)

# =========================================================
# 4. 图像预处理
# =========================================================

image_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

def load_image_for_model(img_path):
    """
    返回：
        image tensor: [1, 3, H, W]
        ori_size: (H, W)
    """
    abs_img_path = to_abs_path(img_path)

    if not os.path.exists(abs_img_path):
        raise FileNotFoundError('Image not found: {}'.format(abs_img_path))

    image = Image.open(abs_img_path).convert('RGB')
    ori_size = image.size[::-1]  # PIL: W,H -> H,W

    image = image_transform(image)
    image = image.unsqueeze(0)

    return image, ori_size

def save_pseudo_mask(pseudo, save_path):
    """
    保存为单通道灰度 PNG。
    像素值为类别 id：0,1,2,...,7
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    pseudo = pseudo.astype(np.uint8)
    Image.fromarray(pseudo, mode='L').save(save_path)

# =========================================================
# 5. 创建模型和加载权重
# =========================================================

def build_model():
    model = CreateModel(MODEL_NAME, NUM_CLASSES)
    return model

def load_checkpoint(model, ckpt_path):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError('Checkpoint not found: {}'.format(ckpt_path))

    print('Loading checkpoint:')
    print(ckpt_path)

    try:
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=DEVICE)

    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt

    new_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    load_result = model.load_state_dict(new_state_dict, strict=False)

    print('Checkpoint loaded.')

    if hasattr(load_result, 'missing_keys'):
        print('Missing keys:', load_result.missing_keys)
        if len(load_result.missing_keys) > 20:
            print('Warning: too many missing keys! Please check checkpoint loading.')

    if hasattr(load_result, 'unexpected_keys'):
        print('Unexpected keys:', load_result.unexpected_keys)
        if len(load_result.unexpected_keys) > 20:
            print('Warning: too many unexpected keys! Please check checkpoint loading.')

    return model

def extract_logits(output):
    """
    兼容不同模型输出格式。
    默认取 output[0] 作为主分割输出。
    """
    logits = output

    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    if isinstance(logits, dict):
        if 'out' in logits:
            logits = logits['out']
        elif 'pred' in logits:
            logits = logits['pred']
        else:
            raise RuntimeError(
                'Model output is dict, but no known key found. Keys: {}'.format(logits.keys())
            )

    return logits

@torch.no_grad()
def predict_prob_tta(model, img_tensor, ori_size):
    """
    使用多尺度 + flip TTA 预测概率。

    return:
        prob_avg: [1, C, H, W]
        scale_pred_list: list，每个元素是一个尺度下的预测类别图 [H, W]
    """
    prob_sum = None
    tta_count = 0

    scale_pred_list = []

    _, _, h, w = img_tensor.shape

    for scale in TTA_SCALES:
        if scale == 1.0:
            scaled_img = img_tensor
        else:
            new_h = int(h * scale)
            new_w = int(w * scale)

            scaled_img = F.interpolate(
                img_tensor,
                size=(new_h, new_w),
                mode='bilinear',
                align_corners=False
            )

        prob_scale_sum = None
        scale_tta_count = 0

        # 当前尺度原图预测
        output = model(scaled_img)
        logits = extract_logits(output)

        if logits.shape[-2:] != ori_size:
            logits = F.interpolate(
                logits,
                size=ori_size,
                mode='bilinear',
                align_corners=False
            )

        prob = torch.softmax(logits, dim=1)

        prob_scale_sum = prob
        scale_tta_count += 1

        if prob_sum is None:
            prob_sum = prob
        else:
            prob_sum = prob_sum + prob

        tta_count += 1

        # 当前尺度 flip TTA
        if USE_FLIP_TTA:
            flipped_img = torch.flip(scaled_img, dims=[3])

            output_flip = model(flipped_img)
            logits_flip = extract_logits(output_flip)

            logits_flip = torch.flip(logits_flip, dims=[3])

            if logits_flip.shape[-2:] != ori_size:
                logits_flip = F.interpolate(
                    logits_flip,
                    size=ori_size,
                    mode='bilinear',
                    align_corners=False
                )

            prob_flip = torch.softmax(logits_flip, dim=1)

            prob_scale_sum = prob_scale_sum + prob_flip
            scale_tta_count += 1

            prob_sum = prob_sum + prob_flip
            tta_count += 1

        # 当前尺度内部先平均，再取 argmax
        prob_scale_avg = prob_scale_sum / max(scale_tta_count, 1)
        pred_scale = torch.argmax(prob_scale_avg, dim=1)
        pred_scale = pred_scale.squeeze(0).cpu().numpy().astype(np.uint8)
        scale_pred_list.append(pred_scale)

    prob_avg = prob_sum / max(tta_count, 1)

    return prob_avg, scale_pred_list

def build_multi_scale_consistency_mask(scale_pred_list, mode='all'):
    """
    根据不同尺度的预测结果，构建一致性 mask。

    scale_pred_list:
        list of [H, W]

    return:
        consistency_mask: [H, W] bool
    """
    if len(scale_pred_list) == 0:
        raise ValueError('scale_pred_list is empty.')

    if len(scale_pred_list) == 1:
        return np.ones_like(scale_pred_list[0], dtype=bool)

    pred_stack = np.stack(scale_pred_list, axis=0)  # [S, H, W]

    if mode == 'all':
        consistency_mask = np.all(pred_stack == pred_stack[0:1], axis=0)

    elif mode == 'majority':
        s, h, w = pred_stack.shape
        consistency_mask = np.zeros((h, w), dtype=bool)
        need_count = s // 2 + 1

        for i in range(h):
            for j in range(w):
                _, counts = np.unique(pred_stack[:, i, j], return_counts=True)
                if counts.max() >= need_count:
                    consistency_mask[i, j] = True
    else:
        raise ValueError('Unknown SCALE_CONSISTENCY_MODE: {}'.format(mode))

    return consistency_mask

def apply_class_adaptive_threshold(pseudo_raw, conf, ignore_index):
    """
    根据不同类别使用不同置信度阈值。
    """
    pseudo_save = pseudo_raw.copy()

    if not USE_CLASS_ADAPTIVE_THR:
        if CONFIDENCE_THR > 0:
            pseudo_save[conf < CONFIDENCE_THR] = ignore_index
        return pseudo_save

    for c in range(NUM_CLASSES):
        if c == ignore_index:
            continue

        class_thr = CLASS_CONF_THR.get(c, CONFIDENCE_THR)
        class_mask = (pseudo_raw == c)
        low_conf_mask = class_mask & (conf < class_thr)

        pseudo_save[low_conf_mask] = ignore_index

    return pseudo_save

# =========================================================
# 6. 打印统计结果
# =========================================================

def print_confidence_statistics(
    total_pixels,
    thr_pass_pixels,
    thr_effective_pixels,
    thr_class_pixels,
    saved_valid_ratios,
    skipped_low_valid,
    final_effective_pixels,
    final_class_pixels
):
    print()
    print('=' * 100)
    print('Confidence threshold statistics')
    print('=' * 100)

    print('Total pixels:', total_pixels)
    print()

    for thr in THR_LIST:
        pass_ratio = thr_pass_pixels[thr] / total_pixels if total_pixels > 0 else 0.0
        effective_ratio = thr_effective_pixels[thr] / total_pixels if total_pixels > 0 else 0.0

        print(
            'thr >= {:.2f} | conf-pass ratio: {:.6f} | effective-train ratio: {:.6f}'.format(
                thr,
                pass_ratio,
                effective_ratio
            )
        )

    print()
    print('=' * 100)
    print('Saved pseudo valid statistics')
    print('=' * 100)

    print('CONFIDENCE_THR:', CONFIDENCE_THR)
    print('MIN_VALID_RATIO:', MIN_VALID_RATIO)
    print('Skipped by low valid ratio:', skipped_low_valid)

    if len(saved_valid_ratios) > 0:
        print('Mean saved valid pixel ratio:', float(np.mean(saved_valid_ratios)))
        print('Min saved valid pixel ratio :', float(np.min(saved_valid_ratios)))
        print('Max saved valid pixel ratio :', float(np.max(saved_valid_ratios)))
    else:
        print('No saved pseudo labels.')

    print()
    print('=' * 100)
    print('Per-class pseudo label distribution under each threshold')
    print('=' * 100)

    for thr in THR_LIST:
        print()
        print('Threshold >= {:.2f}'.format(thr))

        effective_pixels = thr_effective_pixels[thr]

        if effective_pixels == 0:
            print('No effective pixels under this threshold.')
            continue

        for c in range(CLASS_START, NUM_CLASSES):
            class_count = thr_class_pixels[thr][c]
            ratio_total = class_count / total_pixels if total_pixels > 0 else 0.0
            ratio_valid = class_count / effective_pixels if effective_pixels > 0 else 0.0
            class_name = CLASS_NAMES.get(c, 'class_{}'.format(c))

            print(
                '  class {:d} {:>12s} | pixels: {:>12d} | total ratio: {:.6f} | valid ratio: {:.6f}'.format(
                    c,
                    class_name,
                    class_count,
                    ratio_total,
                    ratio_valid
                )
            )

    print()
    print('=' * 100)
    print('Final saved pseudo label distribution')
    print('=' * 100)

    print('Final effective pixels:', final_effective_pixels)

    if final_effective_pixels == 0:
        print('No final effective pixels.')
    else:
        for c in range(CLASS_START, NUM_CLASSES):
            class_count = final_class_pixels[c]
            ratio = class_count / final_effective_pixels
            class_name = CLASS_NAMES.get(c, 'class_{}'.format(c))

            print(
                '  class {:d} {:>12s} | pixels: {:>12d} | final valid ratio: {:.6f}'.format(
                    c,
                    class_name,
                    class_count,
                    ratio
                )
            )

    print()
    print('=' * 100)
    print('阈值选择参考')
    print('=' * 100)
    print('建议优先看：')
    print('  1) 0.90 下整体 effective-train ratio 是否太低')
    print('  2) 0.90 下 water / barren 等小类是否几乎没像素')
    print('  3) Final saved pseudo label distribution 是否过度偏向大类')
    print('  4) 如果 valid ratio 太低，可尝试 SCALE_CONSISTENCY_MODE = majority')
    print('=' * 100)
    print()

# =========================================================
# 7. 给 reliable 数据生成伪标签
# =========================================================

@torch.no_grad()
def generate_pseudo_for_reliable(reliable_data):
    model = build_model()
    model = model.to(DEVICE)

    model = load_checkpoint(model, STAGE1_CKPT)
    model.eval()

    reliable_with_pseudo = []

    total_pixels = 0
    thr_pass_pixels = {thr: 0 for thr in THR_LIST}
    thr_effective_pixels = {thr: 0 for thr in THR_LIST}
    thr_class_pixels = {
        thr: {c: 0 for c in range(NUM_CLASSES)}
        for thr in THR_LIST
    }

    saved_valid_ratios = []
    skipped_low_valid = 0

    final_effective_pixels = 0
    final_class_pixels = {c: 0 for c in range(NUM_CLASSES)}

    print()
    print('Start generating pseudo labels.')
    print('Reliable num:', len(reliable_data))
    print('Pseudo root:', PSEUDO_ROOT)
    print('Confidence threshold for saving:', CONFIDENCE_THR)
    print('Threshold list for statistics:', THR_LIST)
    print('Ignore index:', IGNORE_INDEX)
    print('USE_FLIP_TTA:', USE_FLIP_TTA)
    print('TTA_SCALES:', TTA_SCALES)
    print('USE_MULTI_SCALE_CONSISTENCY:', USE_MULTI_SCALE_CONSISTENCY)
    print('SCALE_CONSISTENCY_MODE:', SCALE_CONSISTENCY_MODE)
    print('USE_CLASS_ADAPTIVE_THR:', USE_CLASS_ADAPTIVE_THR)
    print('CLASS_CONF_THR:', CLASS_CONF_THR)
    print('MIN_VALID_RATIO:', MIN_VALID_RATIO)
    print('USE_BOUNDARY_IGNORE:', USE_BOUNDARY_IGNORE)
    print()

    for img_path, _ in tqdm(reliable_data):
        abs_img_path = to_abs_path(img_path)

        img_tensor, ori_size = load_image_for_model(abs_img_path)
        img_tensor = img_tensor.to(DEVICE)

        # 多尺度 + flip TTA 预测
        prob, scale_pred_list = predict_prob_tta(model, img_tensor, ori_size)
        conf, pseudo = torch.max(prob, dim=1)

        conf = conf.squeeze(0).cpu().numpy()
        pseudo_raw = pseudo.squeeze(0).cpu().numpy().astype(np.uint8)

        h, w = pseudo_raw.shape
        num_pix = h * w
        total_pixels += num_pix

        # 统计不同统一阈值下的分布
        for thr in THR_LIST:
            pass_mask = conf >= thr
            thr_pass_pixels[thr] += int(pass_mask.sum())

            if 0 <= IGNORE_INDEX < NUM_CLASSES:
                effective_mask = pass_mask & (pseudo_raw != IGNORE_INDEX)
            else:
                effective_mask = pass_mask

            thr_effective_pixels[thr] += int(effective_mask.sum())

            for c in range(NUM_CLASSES):
                class_mask = pass_mask & (pseudo_raw == c)
                thr_class_pixels[thr][c] += int(class_mask.sum())

        # =====================================================
        # Step 1: 类别自适应阈值过滤
        # =====================================================
        pseudo_save = apply_class_adaptive_threshold(
            pseudo_raw=pseudo_raw,
            conf=conf,
            ignore_index=IGNORE_INDEX
        )

        # =====================================================
        # Step 2: 多尺度一致性过滤
        # =====================================================
        if USE_MULTI_SCALE_CONSISTENCY:
            consistency_mask = build_multi_scale_consistency_mask(
                scale_pred_list=scale_pred_list,
                mode=SCALE_CONSISTENCY_MODE
            )
            pseudo_save[~consistency_mask] = IGNORE_INDEX

        # =====================================================
        # Step 3: boundary ignore（这版默认不开）
        # =====================================================
        if USE_BOUNDARY_IGNORE:
            pass

        saved_valid_ratio = float(np.mean(pseudo_save != IGNORE_INDEX))
        saved_valid_ratios.append(saved_valid_ratio)

        # 统计最终保存伪标签的类别分布
        final_effective_mask = pseudo_save != IGNORE_INDEX
        final_effective_pixels += int(final_effective_mask.sum())

        for c in range(NUM_CLASSES):
            final_class_pixels[c] += int(np.sum(pseudo_save == c))

        pseudo_save_path = get_pseudo_save_path(abs_img_path)
        save_pseudo_mask(pseudo_save, pseudo_save_path)

        # 有效像素比例太低，不加入 merged txt
        if saved_valid_ratio < MIN_VALID_RATIO:
            skipped_low_valid += 1
            continue

        img_path_for_txt = keep_path_style(abs_img_path)
        pseudo_path_for_txt = keep_path_style(pseudo_save_path)

        reliable_with_pseudo.append((img_path_for_txt, pseudo_path_for_txt))

    print_confidence_statistics(
        total_pixels=total_pixels,
        thr_pass_pixels=thr_pass_pixels,
        thr_effective_pixels=thr_effective_pixels,
        thr_class_pixels=thr_class_pixels,
        saved_valid_ratios=saved_valid_ratios,
        skipped_low_valid=skipped_low_valid,
        final_effective_pixels=final_effective_pixels,
        final_class_pixels=final_class_pixels
    )

    return reliable_with_pseudo

# =========================================================
# 8. 主函数：生成 merged txt
# =========================================================

def main():
    print('DATA_ROOT   :', DATA_ROOT)
    print('LABELED_TXT :', LABELED_TXT)
    print('RELIABLE_TXT:', RELIABLE_TXT)
    print('MERGED_TXT  :', MERGED_TXT)
    print('STAGE1_CKPT :', STAGE1_CKPT)
    print('PSEUDO_ROOT :', PSEUDO_ROOT)
    print('MODEL_NAME  :', MODEL_NAME)
    print('NUM_CLASSES :', NUM_CLASSES)
    print('IGNORE_INDEX:', IGNORE_INDEX)
    print('CONF_THR    :', CONFIDENCE_THR)
    print('THR_LIST    :', THR_LIST)
    print('USE_FLIP_TTA:', USE_FLIP_TTA)
    print('TTA_SCALES  :', TTA_SCALES)
    print('USE_MULTI_SCALE_CONSISTENCY:', USE_MULTI_SCALE_CONSISTENCY)
    print('SCALE_CONSISTENCY_MODE:', SCALE_CONSISTENCY_MODE)
    print('USE_CLASS_ADAPTIVE_THR:', USE_CLASS_ADAPTIVE_THR)
    print('CLASS_CONF_THR:', CLASS_CONF_THR)
    print('MIN_VALID_RATIO:', MIN_VALID_RATIO)
    print('USE_BOUNDARY_IGNORE:', USE_BOUNDARY_IGNORE)
    print('REAL_LABEL_REPEAT:', REAL_LABEL_REPEAT)
    print('DEVICE      :', DEVICE)
    print()

    labeled_data = read_txt(LABELED_TXT)
    reliable_data = read_txt(RELIABLE_TXT)

    print('Original labeled num:', len(labeled_data))
    print('Reliable num        :', len(reliable_data))

    # 原始 labeled 统一写绝对路径
    labeled_data_abs = []

    for img_path, mask_path in labeled_data:
        img_path_abs = keep_path_style(img_path)
        mask_path_abs = keep_path_style(mask_path)
        labeled_data_abs.append((img_path_abs, mask_path_abs))

    # 给 reliable 数据生成伪标签
    reliable_with_pseudo = generate_pseudo_for_reliable(reliable_data)

    # 去重：防止 reliable 里面包含原始 labeled 图像
    labeled_img_set = set([x[0] for x in labeled_data_abs])

    reliable_with_pseudo_clean = []

    for img_path, pseudo_path in reliable_with_pseudo:
        if img_path not in labeled_img_set:
            reliable_with_pseudo_clean.append((img_path, pseudo_path))

    # 真实 labeled 重复
    repeated_labeled_data = labeled_data_abs * REAL_LABEL_REPEAT

    # 合并
    merged_data = repeated_labeled_data + reliable_with_pseudo_clean

    write_txt(merged_data, MERGED_TXT)

    print()
    print('=' * 100)
    print('Done.')
    print('=' * 100)
    print('Original labeled num             :', len(labeled_data_abs))
    print('Real label repeat                :', REAL_LABEL_REPEAT)
    print('Repeated labeled num             :', len(repeated_labeled_data))
    print('Reliable pseudo num before clean :', len(reliable_with_pseudo))
    print('Reliable pseudo num after clean  :', len(reliable_with_pseudo_clean))
    print('Merged labeled num               :', len(merged_data))
    print('Output merged txt:')
    print(MERGED_TXT)
    print('Pseudo root:')
    print(PSEUDO_ROOT)
    print('=' * 100)

if __name__ == '__main__':
    main()