import numpy as np
import torch
import random
from torch.utils.data import DataLoader
from dataloader.dataset_seg import DataSet_RSseg, DataSet_Cityscapes

def make_worker_init_fn(base_seed):
    def seed_worker(worker_id):
        worker_seed = base_seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return seed_worker

def CreateDataLoader(args):
    if 'ISPRS' in args.data_dir or 'LoveDA' in args.data_dir or 'DeepGlobe' in args.data_dir:
        train_lbl_dataset = DataSet_RSseg(
            args.data_dir,
            args.train_lbl_list,
            mode='train_l',
            ignore_index=args.ignore_index
        )
        train_unl_dataset = DataSet_RSseg(
            args.data_dir,
            args.train_unl_list,
            mode='train_u',
            ignore_index=args.ignore_index
        )
        val_dataset = DataSet_RSseg(
            args.data_dir,
            args.val_list,
            mode='val',
            ignore_index=args.ignore_index
        )

    # 固定 DataLoader shuffle 随机性
    g_l = torch.Generator()
    g_l.manual_seed(args.seed)

    g_u = torch.Generator()
    g_u.manual_seed(args.seed + 1)

    g_v = torch.Generator()
    g_v.manual_seed(args.seed + 2)

    train_lbl_loader = DataLoader(
        train_lbl_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=False,
        generator=g_l,
        worker_init_fn=make_worker_init_fn(args.seed + 100)
    )

    train_unl_loader = DataLoader(
        train_unl_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=False,
        generator=g_u,
        worker_init_fn=make_worker_init_fn(args.seed + 200)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=12,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=False,
        generator=g_v,
        worker_init_fn=make_worker_init_fn(args.seed + 300)
    )

    return train_lbl_loader, train_unl_loader, val_loader
def CreateTestDataLoader(dir_test, list_test, mode='val', batch_size=12):
    test_dataset = DataSet_RSseg(dir_test, list_test, mode=mode)
    test_dataloader = DataLoader(test_dataset,
                                  batch_size=batch_size,
                                  shuffle=False,
                                  drop_last=False,
                                  pin_memory=False)

    return test_dataloader