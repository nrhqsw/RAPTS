import os
import json
import torch
import torch.nn as nn
import numpy as np
import os.path as osp
import torch.nn.functional as F
from PIL import Image
from dataloader import CreateTestDataLoader
from models import CreateModel
from torch.autograd import Variable
from options.test_options import TestOptions
from utils.metric import Evaluator
from utils import *
import cv2
import matplotlib.pyplot as plt
import openpyxl
from datetime import datetime

torch.set_num_threads(2)
torch.set_printoptions(precision=3)
np.set_printoptions(precision=3)

def test(num_classes, loader, model, ignore_index):
    real_perc = torch.zeros(num_classes)
    pred_perc = torch.zeros(num_classes)

    model.eval()
    metric = Evaluator(num_class=num_classes)

    with torch.no_grad():
        for j, (img, lbl, _) in enumerate(loader):

            if j % 10 == 0:
                print('testing batch:', j, '/', len(loader))

            img = img.cuda()
            b, _, h, w = img.size()

            pred = model(img).permute(0, 2, 3, 1).reshape(-1, num_classes).cpu()
            prob = F.softmax(pred, dim=-1)
            lbl = lbl.reshape(-1)
            max_prob, pl = torch.max(prob, dim=-1)

            metric.add_batch(
                lbl.cpu().detach().numpy(),
                pl.cpu().detach().numpy()
            )

            for i in range(num_classes):
                real_perc[i] += (lbl == i).sum()
                pred_perc[i] += (pl == i).sum()

    acc = metric.Pixel_Accuracy()
    Precision, Recall = metric.Precision_Recall()
    IoU = np.around(metric.Intersection_over_Union() * 100, 2)
    F1 = np.around(metric.F1_Score() * 100, 2)
    Kappa = np.around(metric.Kappa(), 4)

    IoU = np.delete(IoU, ignore_index, axis=0)
    F1 = np.delete(F1, ignore_index, axis=0)

    real_perc = real_perc / real_perc.sum()
    pred_perc = pred_perc / pred_perc.sum()
    real_perc = torch.round(real_perc * 10 ** 3) / 10 ** 3
    pred_perc = torch.round(pred_perc * 10 ** 3) / 10 ** 3

    print('real_perc: ', real_perc)
    print('pred_perc: ', pred_perc)
    print('IoU:       ', IoU, np.mean(IoU))
    print('F1:        ', F1, np.mean(F1))
    print('Kappa:     ', Kappa)
    print('Precision: ', Precision)
    print('Recall:    ', Recall)

    return IoU, F1, Kappa, real_perc, pred_perc, Precision, Recall

if __name__ == '__main__':
    opt = TestOptions()
    args = opt.initialize()

    data_dir = os.path.join(
        args.data_dir,
        args.dataset.replace('ISPRS_', 'ISPRS/')
    )

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    model = CreateModel(args.model, args.num_classes).cuda()

    # =========================
    # checkpoint 路径
    # =========================
    checkpoint_file = r'/root/autodl-tmp/pythonProject1/RS-DWL-main/checkpoints/SegFormer/DWL_STPP_stage0_onlysup/20260804_234651/DeepGlobe_Landcover_1.0_0.5_epoch5.pth'

    print('Loading checkpoint:', checkpoint_file)
    print('Exists:', os.path.exists(checkpoint_file))

    resume = torch.load(
        checkpoint_file,
        map_location='cuda',
        weights_only=False
    )

    model.load_state_dict(resume['state_dict'], strict=False)

    print('Loaded checkpoint successfully.')

    if 'epoch' in resume:
        print('epoch:', resume['epoch'])

    if 'best_mIoU' in resume:
        print('best_mIoU:', resume['best_mIoU'])

    print('Tested...')

    test_loader = CreateTestDataLoader(
        data_dir,
        'lists/test.txt',
        batch_size=args.batch_size
    )

    test_IoU, test_F1, test_Kappa, real_perc, pred_perc, Precision, Recall = test(
        args.num_classes,
        test_loader,
        model,
        args.ignore_index
    )

    mean_IoU = np.around(np.mean(test_IoU), 2)
    mean_F1 = np.around(np.mean(test_F1), 2)

    test_IoU = np.append(test_IoU, mean_IoU)
    test_F1 = np.append(test_F1, mean_F1)

    # =========================
    # 输出目录
    # =========================
    os.makedirs('./outputs', exist_ok=True)

    # =========================
    # 1. 保存 Excel
    # =========================
    excel_metric = [
        args.dataset,
        str(args.percent),
        args.method
    ]

    for idx in range(len(test_IoU)):
        if idx + 1 < len(test_IoU):
            excel_metric.append(f"{test_IoU[idx]}/{test_F1[idx]}")
        else:
            excel_metric.append(f"{test_IoU[idx]}/{test_F1[idx]}/{str(test_Kappa)}")

    excel_file = './outputs/test_metric.xlsx'

    if not os.path.isfile(excel_file):
        workbook = openpyxl.Workbook()
        sheet = workbook.active

        header = ['dataset', 'percent', 'method']

        for i in range(len(test_IoU) - 1):
            header.append(f'class_{i}_IoU/F1')

        header.append('mIoU/mF1/Kappa')

        for col, name in enumerate(header, 1):
            sheet.cell(row=1, column=col).value = name

        workbook.save(excel_file)

    workbook = openpyxl.load_workbook(excel_file)
    sheet = workbook.active
    next_row = sheet.max_row + 1

    for col, data in enumerate(excel_metric, 1):
        cell = sheet.cell(row=next_row, column=col)
        cell.value = data

    workbook.save(excel_file)

    # =========================
    # 2. 保存 TXT，追加模式
    # =========================
    txt_file = './outputs/test_metric.txt'

    with open(txt_file, 'a', encoding='utf-8') as f:
        f.write('=' * 70 + '\n')
        f.write('Test Result\n')
        f.write('=' * 70 + '\n')

        f.write(f'Time      : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        f.write(f'Dataset   : {args.dataset}\n')
        f.write(f'Percent   : {args.percent}\n')
        f.write(f'Method    : {args.method}\n')
        f.write(f'Model     : {args.model}\n')
        f.write(f'Checkpoint: {checkpoint_file}\n\n')

        f.write('Class Metrics:\n')
        f.write('-' * 70 + '\n')
        f.write(f'{"Class":<12}{"IoU":>12}{"F1":>12}\n')
        f.write('-' * 70 + '\n')

        for i in range(len(test_IoU) - 1):
            f.write(f'Class_{i:<6}{test_IoU[i]:>12.2f}{test_F1[i]:>12.2f}\n')

        f.write('-' * 70 + '\n')
        f.write(f'{"Mean":<12}{mean_IoU:>12.2f}{mean_F1:>12.2f}\n')
        f.write('-' * 70 + '\n\n')

        f.write('Overall:\n')
        f.write(f'  mIoU  : {mean_IoU:.2f}\n')
        f.write(f'  mF1   : {mean_F1:.2f}\n')
        f.write(f'  Kappa : {test_Kappa}\n\n')

        f.write('Distribution:\n')
        f.write(f'  real_perc: {real_perc.tolist()}\n')
        f.write(f'  pred_perc: {pred_perc.tolist()}\n\n')

        f.write('Precision:\n')
        f.write(f'  {Precision}\n\n')

        f.write('Recall:\n')
        f.write(f'  {Recall}\n\n')

        f.write('\n')

    print()
    print('Excel result saved to:', os.path.abspath(excel_file))
    print('TXT result saved to  :', os.path.abspath(txt_file))
    print('注意：TXT 使用追加模式，重新运行后新结果会接在旧结果后面。')
    print()