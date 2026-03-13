import argparse
import os
import random
import time

import numpy as np
import torch
from torch.cuda import amp

from Dataloader import dataloader
from Loss_fun import make_loss
from VID_Test import test
from VID_Trans_model import VID_Trans
from utility import AverageMeter, optimizer as build_optimizer, scheduler as build_scheduler


CENTER_LOSS_WEIGHT = 0.0005


def set_seed(seed=1234):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VID-Trans-ReID camera-removed + MetaBIN training')
    parser.add_argument('--Dataset_name', required=True, help='Dataset name', type=str)
    parser.add_argument('--model_path', required=True, help='ViT pretrained weight path', type=str)
    parser.add_argument('--output_dir', default='./output_camera_removed_metabin', help='Checkpoint output directory', type=str)
    parser.add_argument('--epochs', default=120, help='Number of epochs', type=int)
    parser.add_argument('--eval_every', default=10, help='Evaluate every N epochs', type=int)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--seq_len', default=4, type=int)
    parser.add_argument('--seed', default=1234, type=int)
    parser.add_argument('--center_w', default=CENTER_LOSS_WEIGHT, type=float)
    parser.add_argument('--use_local_center', action='store_true', help='Optional: add shared local center loss (off by default for cleaner ablation)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    train_loader, _, num_classes, camera_num, _, q_val_loader, g_val_loader = dataloader(
        args.Dataset_name,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_workers=args.num_workers,
    )
    model = VID_Trans(num_classes=num_classes, camera_num=camera_num, pretrainpath=args.model_path)

    loss_fun, center_criterion_global, center_criterion_local = make_loss(
        num_classes=num_classes,
        use_local_center=args.use_local_center,
    )
    optimizer_center_global = torch.optim.SGD(center_criterion_global.parameters(), lr=0.5)
    optimizer_center_local = None
    if center_criterion_local is not None:
        optimizer_center_local = torch.optim.SGD(center_criterion_local.parameters(), lr=0.5)

    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer, num_epochs=args.epochs)
    scaler = amp.GradScaler(enabled=torch.cuda.is_available())

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    center_criterion_global = center_criterion_global.to(device)
    if center_criterion_local is not None:
        center_criterion_local = center_criterion_local.to(device)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    best_rank1 = -1.0
    best_mAP = -1.0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        scheduler.step(epoch)
        model.train()

        for iteration, (img, pid, _target_cam, labels2) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            optimizer_center_global.zero_grad()
            if optimizer_center_local is not None:
                optimizer_center_local.zero_grad()

            img = img.to(device)
            pid = pid.to(device)
            labels2 = labels2.to(device)

            with amp.autocast(enabled=torch.cuda.is_available()):
                score, feat, a_vals = model(img, pid)
                attn_noise = a_vals * labels2
                attn_loss = attn_noise.sum(1).mean()
                loss_id, center_loss = loss_fun(score, feat, pid)
                loss = loss_id + args.center_w * center_loss + attn_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)

            scale_back = 1.0 / args.center_w
            for param in center_criterion_global.parameters():
                if param.grad is not None:
                    param.grad.data *= scale_back
            scaler.step(optimizer_center_global)

            if optimizer_center_local is not None:
                for param in center_criterion_local.parameters():
                    if param.grad is not None:
                        param.grad.data *= scale_back
                scaler.step(optimizer_center_local)

            scaler.update()

            if isinstance(score, list):
                acc = (score[0].max(1)[1] == pid).float().mean()
            else:
                acc = (score.max(1)[1] == pid).float().mean()

            loss_meter.update(loss.item(), img.shape[0])
            acc_meter.update(acc.item(), 1)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if iteration % 50 == 0:
                print(
                    'Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}'.format(
                        epoch, iteration, len(train_loader), loss_meter.avg, acc_meter.avg, scheduler._get_lr(epoch)[0]
                    )
                )

        epoch_time = time.time() - start_time
        print('Epoch {} finished in {:.1f}s'.format(epoch, epoch_time))

        if epoch % args.eval_every == 0:
            model.eval()
            rank1, mAP = test(model, q_val_loader, g_val_loader, use_gpu=torch.cuda.is_available())
            print('CMC: %.4f, mAP : %.4f' % (rank1, mAP))
            latest_path = os.path.join(args.output_dir, f'{args.Dataset_name}_camera_removed_metabin_latest.pth')
            torch.save(model.state_dict(), latest_path)
            if (rank1 > best_rank1) or (rank1 == best_rank1 and mAP > best_mAP):
                best_rank1 = rank1
                best_mAP = mAP
                best_path = os.path.join(args.output_dir, f'{args.Dataset_name}_camera_removed_metabin_best.pth')
                torch.save(model.state_dict(), best_path)
                print(f'[OK] Saved best checkpoint: {best_path}')
