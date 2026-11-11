import os
import torch
import torch.nn.functional as F
from options.train_options import TrainOptions
from utils.util import Timer, AverageMeter, AverageVector
from dataloader import CreateDataLoader
from itertools import cycle
from models import CreateModel
import numpy as np
from evaluate import evaluate
import random
from utils.util import *
import cv2
from datetime import datetime
torch.set_num_threads(4)
torch.set_printoptions(precision=3)
np.set_printoptions(precision=3)

def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
def apply_stage_config(args):
    """
    根据 args.stage 修改训练配置。
    因为你不使用终端命令，所以只需要在 TrainOptions 里改 default。
    """

    # 保存原始全部无标注列表
    args.train_unl_list_all = args.train_unl_list

    if args.stage == 'normal':
        # 原始训练逻辑，不做任何改动
        args.exp_name = args.method
        print('\n[Stage Config] Normal training.\n')

    elif args.stage == 'stage0_onlysup':
        # 第一次：只用有标注训练，用来筛 reliable
        args.method = 'Sup'
        args.restore = False
        args.exp_name = 'DWL_STPP_stage0_onlysup'

        print('\n[Stage Config] Stage0: only supervised training.')
        print('[Stage Config] method = Sup')

    elif args.stage == 'stage1_reliable_dwl':
        # 第二次：有标注 + reliable 无标注，重新跑 DWL
        args.restore = False
        args.train_unl_list = args.reliable_unl_list
        args.exp_name = 'DWL_STPP_stage1_reliable'

        print('\n[Stage Config] Stage1: DWL with reliable unlabeled images.')
        print('[Stage Config] epochs = 40')
        print('[Stage Config] reliable unlabeled list = {}\n'.format(args.train_unl_list))

    elif args.stage == 'stage2_all_dwl':
        # 第三次：加载 Stage1 best，用全部无标注继续跑 DWL
        args.method = 'DWL'

        args.restore = True
        args.train_unl_list = args.train_unl_list_all
        args.exp_name = 'DWL_STPP_stage2_all'

        print('\n[Stage Config] Stage2: DWL with all unlabeled images.')
        print('[Stage Config] method = DWL')
        print('[Stage Config] init ckpt = {}\n'.format(args.init_ckpt))

    else:
        raise ValueError('Unknown stage: {}'.format(args.stage))

    return args
def main():
    _t = {'epoch_time': Timer()}
    _t['epoch_time'].tic()

    # 读取参数
    # get args parameters
    opt = TrainOptions()
    args = opt.initialize()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    percent = str(args.percent)

    # 处理数据路径
    args.train_lbl_list = args.train_lbl_list.replace('percent', percent)
    args.train_unl_list = args.train_unl_list.replace('percent', percent)

    # reliable list 也做一下 percent 替换，方便不同标注比例
    args.reliable_unl_list = args.reliable_unl_list.replace('percent', percent)

    args.data_dir = os.path.join(args.data_dir, args.dataset.replace('ISPRS_', 'ISPRS/'))

    # =========================================================
    # 新增：根据 stage 修改 args
    # 注意：必须放在 list 路径 replace 之后
    # =========================================================
    args = apply_stage_config(args)

    method = args.method
    dataset = args.dataset

    opt.print_options(args)

    # 固定随机种子
    set_seed(args.seed)

    # create model
    model = CreateModel(args.model, args.num_classes).cuda()

    # =========================================================
    # Stage1 / Stage2: 加载上一阶段 best 作为初始化
    # 注意：只加载模型权重，不加载 optimizer
    #
    # stage1_reliable_dwl 加载 stage0_onlysup 的 best
    # stage2_all_dwl      加载 stage1_reliable_dwl 的 best
    # =========================================================
    if args.stage in ['stage2_all_dwl']:

        if args.init_ckpt is None or args.init_ckpt == '':
            raise ValueError(
                '{} requires args.init_ckpt, but got empty path.'.format(args.stage)
            )

        if not os.path.exists(args.init_ckpt):
            raise FileNotFoundError(
                '{} init checkpoint not found: {}'.format(args.stage, args.init_ckpt)
            )

        print('Loading previous stage best checkpoint for {}:'.format(args.stage))
        print(args.init_ckpt)

        init_resume = torch.load(
            args.init_ckpt,
            map_location='cuda',
            weights_only=False
        )

        if isinstance(init_resume, dict) and 'state_dict' in init_resume:
            load_result = model.load_state_dict(init_resume['state_dict'], strict=False)
        else:
            load_result = model.load_state_dict(init_resume, strict=False)

        print('Previous stage checkpoint loaded successfully.')

        if hasattr(load_result, 'missing_keys'):
            print('Missing keys:', load_result.missing_keys)

        if hasattr(load_result, 'unexpected_keys'):
            print('Unexpected keys:', load_result.unexpected_keys)

    optimizer = torch.optim.Adam(model.optim_parameters(args), lr=args.learning_rate)

    args.save_dir = os.path.join(args.save_dir, args.model)
    os.makedirs(args.save_dir, exist_ok=True)

    # =========================================================
    # 不同 stage 用不同保存目录，避免互相覆盖
    # 再额外加实时时间 run_time，保证每次训练都有独立目录
    # =========================================================
    if hasattr(args, 'exp_name'):
        exp_name = args.exp_name
    else:
        exp_name = args.method

    # 当前运行时间，例如：20260508_153012
    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')

    save_dir = os.path.join(args.save_dir, exp_name, run_time)
    os.makedirs(save_dir, exist_ok=True)

    print('Current run save_dir:', save_dir)

    best_checkpoint_file = '{}_{}_{}_best.pth'.format(dataset, percent, args.alpha)
    best_checkpoint_file = os.path.join(save_dir, best_checkpoint_file)

    last_checkpoint_file = '{}_{}_{}_last.pth'.format(dataset, percent, args.alpha)
    last_checkpoint_file = os.path.join(save_dir, last_checkpoint_file)

    start_epoch = 0
    if os.path.exists(last_checkpoint_file) and args.restore:
        resume = torch.load(
            last_checkpoint_file,
            map_location='cuda',
            weights_only=False
        )
        model.load_state_dict(resume['state_dict'])

        if 'optimizer' in resume:
            optimizer.load_state_dict(resume['optimizer'])

        start_epoch = resume['epoch'] + 1
        best_acc = resume.get('best_acc', 0)
        best_mIoU = resume.get('best_mIoU', 0)

        print('loading last checkpoint from: {}, epoch: {}, best_mIoU: {}'
              .format(last_checkpoint_file, start_epoch, best_mIoU))
    else:
        best_acc = 0
        best_mIoU = 0
        start_epoch = 0

    # build loader
    print('Loading dataset ...')
    lbl_loader, unl_loader, val_loader = CreateDataLoader(args)

    # =========================================================
    # Sup 阶段只用 labeled loader
    # DWL 阶段用 unlabeled loader
    # =========================================================
    if method == 'Sup':
        iters, total_iters = 0, len(lbl_loader) * args.num_epochs
    else:
        iters, total_iters = 0, len(unl_loader) * args.num_epochs
    # initialize class-wise weight
    cls_memory_l = {i: [torch.ones(1, args.num_classes).cuda()] for i in range(args.num_classes)}
    cls_memory_u = {i: [] for i in range(args.num_classes)}
    cls_memory_gt = {i: [torch.ones(1, args.num_classes).cuda()] for i in range(args.num_classes)}
    losses = AverageMeter()
    losses_l = AverageMeter()
    losses_u = AverageMeter()
    probs_l = AverageMeter()
    probs_u = AverageMeter()

    # -------------------------------------------------------------------#
    # Training, K-means, and Evaluation
    print('Starting training ...')
    for epoch in range(start_epoch, args.num_epochs):
        model.adjust_learning_rate(args, optimizer, epoch, args.num_epochs)

        # =========================================================
        # Stage0/Sup：只遍历有标注数据
        # Stage1/Stage2/DWL：有标注循环 + 无标注
        # =========================================================
        if method == 'Sup':
            loader = lbl_loader
        else:
            loader = zip(cycle(lbl_loader), unl_loader)

        for batch_idx, batch_data in enumerate(loader):

            if method == 'Sup':
                img_l, gt_l, [imgs_l_path, gts_l_path] = batch_data

                img_uw = None
                img_us = None
                gt_u = None
                imgs_u_path = None
                gts_u_path = None

            else:
                (img_l, gt_l, [imgs_l_path, gts_l_path]), \
                    (img_uw, img_us, gt_u, [imgs_u_path, gts_u_path]) = batch_data
            # load data to GPU
            img_l, gt_l = img_l.cuda(), gt_l.cuda()

            if method != 'Sup':
                img_uw, img_us = img_uw.cuda(), img_us.cuda()
                gt_u = gt_u.cuda()

            b, _, h, w = img_l.size()

            # adjust learning rate
            if method == 'Sup':
                iters = epoch * len(lbl_loader) + batch_idx
            else:
                iters = epoch * len(unl_loader) + batch_idx

            # batch_idx training
            optimizer.zero_grad()
            model.train()

            # sup loss
            logit_l = model(img_l)
            prob_l = torch.softmax(logit_l.detach(), dim=1)
            loss_l = F.cross_entropy(logit_l, gt_l, ignore_index=args.ignore_index)
            loss = loss_l

            probs_l.update(prob_l.mean(dim=0).detach().cpu().numpy())
            losses_l.update(loss_l.item(), b)

            # unsuperivised loss
            if method == 'FixMatch':
                with torch.no_grad():
                    logit_uw = model(img_uw)
                logit_us = model(img_us)

                # fixmatch loss
                thr = args.confidence_thr
                prob_uw = torch.softmax(logit_uw.detach(), dim=1)
                max_prob, pseudo_gt = torch.max(prob_uw, dim=1)
                mask = max_prob.ge(thr).float()
                loss_u = (F.cross_entropy(
                    logit_us, pseudo_gt,
                    ignore_index=args.ignore_index,
                    reduction='none'
                ) * mask).mean()

                loss = loss_l + loss_u
                losses_u.update(loss_u.item(), b)
                probs_u.update(prob_uw.mean(dim=0).detach().cpu().numpy())

            if method == 'ST':
                with torch.no_grad():
                    logit_uw = model(img_uw)
                logit_us = model(img_us)

                prob_uw = torch.softmax(logit_uw.detach(), dim=1)
                max_prob, pseudo_gt = torch.max(prob_uw, dim=1)
                loss_u = (F.cross_entropy(
                    logit_us, pseudo_gt,
                    ignore_index=args.ignore_index,
                    reduction='none'
                )).mean()

                loss = loss_l + loss_u
                losses_u.update(loss_u.item(), b)
                probs_u.update(prob_uw.mean(dim=0).detach().cpu().numpy())

            if method == 'ST+DL':
                with torch.no_grad():
                    logit_uw = model(img_uw)
                    logit_uw = logit_uw.detach()
                _, logit_us = model(img_us, return_pseudo_pred=True)

                prob_uw = torch.softmax(logit_uw.detach(), dim=1)
                max_prob_uw, pl_uw = torch.max(prob_uw, dim=1)
                probs_u.update(prob_uw.mean(dim=0).detach().cpu().numpy())

                loss_u = (F.cross_entropy(
                    logit_us, pl_uw,
                    ignore_index=args.ignore_index,
                    reduction='none'
                )).mean()

                loss = loss_l + loss_u
                losses_u.update(loss_u.item(), b)

            if method == 'DWL':
                # get originial and downsampled logits
                with torch.no_grad():
                    logit_uw = model(img_uw)
                    logit_uw = logit_uw.detach()
                _, logit_us = model(img_us, return_pseudo_pred=True)

                # fixmatch loss
                prob_uw = torch.softmax(logit_uw.detach(), dim=1)
                max_prob_uw, pl_uw = torch.max(prob_uw, dim=1)  # N, N
                probs_u.update(prob_uw.mean(dim=0).detach().cpu().numpy())

                # distribution loss
                memory_n_batches = 50
                prob_l_bar = F.interpolate(prob_l, size=(64, 64), mode='nearest').permute(0, 2, 3, 1).reshape(-1, args.num_classes)
                prob_uw_bar = F.interpolate(prob_uw, size=(64, 64), mode='nearest').permute(0, 2, 3, 1).reshape(-1, args.num_classes)
                gt_l_bar = F.interpolate(gt_l.float().unsqueeze(dim=1), size=(64, 64), mode='nearest').squeeze(dim=1).reshape(-1).long()
                pl_uw_bar = F.interpolate(pl_uw.float().unsqueeze(dim=1), size=(64, 64), mode='nearest').squeeze(dim=1).reshape(-1).long()
                gt_u_bar = F.interpolate(gt_u.float().unsqueeze(dim=1), size=(64, 64), mode='nearest').squeeze(dim=1).reshape(-1).long()

                # 整理当前 batch 的无标签预测结果
                logit_us = logit_us.permute(0, 2, 3, 1).reshape(-1, args.num_classes)
                pl_uw = pl_uw.reshape(-1)
                max_prob_uw = max_prob_uw.reshape(-1)
                # 使用之前 batch 累积的历史 memory 计算当前 batch 权重
                wgt_u = calc_wgt_dynamic(cls_memory_u,max_prob_uw,pl_uw,)

                loss_u = (
                        F.cross_entropy(
                            logit_us,
                            pl_uw,
                            ignore_index=args.ignore_index,
                            reduction='none',
                        ) * wgt_u
                ).mean()

                # 当前 batch 的权重计算完成后，再更新 memory
                cls_memory_l = update_cls_memory(
                    cls_memory_l,
                    prob_l_bar.detach(),
                    gt_l_bar,
                    memory_n_batches,
                )

                cls_memory_u = update_cls_memory(
                    cls_memory_u,
                    prob_uw_bar.detach(),
                    pl_uw_bar.detach(),
                    memory_n_batches,
                )

                cls_memory_gt = update_cls_memory(
                    cls_memory_gt,
                    prob_uw_bar.detach(),
                    gt_u_bar.detach(),
                    memory_n_batches,
                )

                if iters > memory_n_batches:
                    loss_u *= 1
                else:
                    loss_u *= 0

                loss = loss_l + loss_u
                losses_u.update(loss_u.item(), b)

            loss.backward()
            losses.update(loss.item(), b)
            optimizer.step()

            # print info
            if (batch_idx + 1) % args.print_freq == 0:
                _t['epoch_time'].toc(average=False)
                if method == 'Sup':
                    print('[Epoch-Iter: [%d]: %d-%d][loss_l: %.4f][lr: %.4f][%.2fs]' %
                          (epoch, batch_idx + 1, total_iters, losses_l.avg,
                           optimizer.param_groups[0]['lr'] * 1e4, _t['epoch_time'].diff))
                else:
                    print('[Epoch-Iter: [%d]: %d-%d][loss_l: %.4f][loss_u: %.4f][lr: %.4f][%.2fs]' %
                          (epoch, batch_idx + 1, total_iters, losses_l.avg, losses_u.avg,
                           optimizer.param_groups[0]['lr'] * 1e4, _t['epoch_time'].diff))

        # evaluation
        val_acc, val_IoU, val_F1, val_mIoU, val_mF1, val_Kappa = evaluate(
            args.num_classes, val_loader, model, ignore_index=args.ignore_index
        )
        print('Val-- mIoU: {:.4f}, mF1: {:.4f}, Kappa: {:.4f}'.format(
            val_mIoU, val_mF1, val_Kappa
        ))
        print('IoU:', val_IoU)
        print('F1 :', val_F1)

        if method == 'DistMatch' or method == 'ST+WL':
            print('Class Bins Pred: \n', cls_bins_u.detach().cpu().numpy())
            print('Class Bins GT  : \n', cls_bins_gt.detach().cpu().numpy())

        # save best checkpoint
        # 注意：best 应该保存“当前验证对应”的模型状态，所以放在参数融合前
        if best_mIoU < val_mIoU:
            best_acc = val_acc
            best_mIoU = val_mIoU
            best_state = {
                'epoch': epoch,
                'best_acc': best_acc,
                'best_mIoU': best_mIoU,
                'val_mIoU': val_mIoU,
                'val_mF1': val_mF1,
                'val_Kappa': val_Kappa,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }
            torch.save(best_state, best_checkpoint_file)
            print('taking snapshot ...')
            print()

        # record val
        record_dir = './records'
        os.makedirs(record_dir, exist_ok=True)

        record_val_file = os.path.join(
            record_dir,
            args.method + '_' + args.dataset + '_' + str(args.percent) + '_' + run_time + '.txt'
        )
        with open(record_val_file, 'a') as f:
            line = str(epoch) + ': '
            line += 'mIoU={:.4f} '.format(val_mIoU)
            line += 'mF1={:.4f} '.format(val_mF1)
            line += 'Kappa={:.4f} '.format(val_Kappa)
            line += 'IoU=' + ' '.join([str(x) for x in val_IoU]) + ' '
            line += 'F1=' + ' '.join([str(x) for x in val_F1]) + ' '
            line += 'Acc=' + str(val_acc)
            f.write(line + '\n')

        if method == 'ST+WL' or method == 'DistMatch':
            record_bin_file = os.path.join(
                record_dir,
                args.method + '_' + args.dataset + '_' + str(args.percent) + '_bin.txt'
            )
            with open(record_bin_file, 'a') as f:
                np.savetxt(f, cls_bins_u.detach().cpu().numpy(), fmt='%0.5f')
                f.write("---" + "\n")

        # 参数融合
        # 注意：last 要保存“真正下一轮训练开始前”的最新状态，所以放在这里之后保存
        if method == 'ST+DL' or method == 'DWL':
            if args.model == 'SegFormer':
                for param, pseudo_param in zip(model.decoder.linear_pred.parameters(),
                                               model.decoder.pseudo_linear_pred.parameters()):
                    param.data = pseudo_param.data * args.alpha + param.data * (1 - args.alpha)

            if args.model == 'HRNet':
                for param, pseudo_param in zip(model.last_layer.parameters(),
                                               model.pseudo_last_layer.parameters()):
                    param.data = pseudo_param.data * 0.5 + param.data * 0.5

            if args.model == 'DeepLab_V3plus':
                for param, pseudo_param in zip(model.classifier.parameters(),
                                               model.pseudo_classifier.parameters()):
                    param.data = pseudo_param.data * 0.5 + param.data * 0.5

            if args.model == 'EfficientUNet':
                for param, pseudo_param in zip(model.final_conv.parameters(),
                                               model.pseudo_final_conv.parameters()):
                    param.data = pseudo_param.data * 0.5 + param.data * 0.5

        # save last checkpoint
        last_state = {
            'epoch': epoch,
            'best_acc': best_acc,
            'best_mIoU': best_mIoU,
            'val_mIoU': val_mIoU,
            'val_mF1': val_mF1,
            'val_Kappa': val_Kappa,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        torch.save(last_state, last_checkpoint_file)
        # =========================================================
        # Stage0: 固定保存 epoch10 / 20 / 30 / 40
        # 这些 checkpoint 用于后续 select_reliable.py 筛选可靠图片
        # =========================================================
        if args.stage == 'stage0_onlysup':
            save_fixed_epochs = [int(x) for x in args.save_fixed_epochs.split(',')]

            current_epoch_num = epoch + 1

            if current_epoch_num in save_fixed_epochs:
                fixed_checkpoint_file = '{}_{}_{}_epoch{}.pth'.format(
                    dataset, percent, args.alpha, current_epoch_num
                )
                fixed_checkpoint_file = os.path.join(save_dir, fixed_checkpoint_file)

                fixed_state = {
                    'epoch': epoch,
                    'best_acc': best_acc,
                    'best_mIoU': best_mIoU,
                    'val_mIoU': val_mIoU,
                    'val_mF1': val_mF1,
                    'val_Kappa': val_Kappa,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }

                torch.save(fixed_state, fixed_checkpoint_file)
                print('Saved fixed checkpoint for reliable selection:', fixed_checkpoint_file)

        # reset the weight / meter
        losses.reset()
        losses_l.reset()
        losses_u.reset()
        probs_l.reset()
        probs_u.reset()

        _t['epoch_time'].tic()

if __name__ == '__main__':
    main()
