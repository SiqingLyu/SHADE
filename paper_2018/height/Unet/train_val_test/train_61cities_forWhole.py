# -*- coding: UTF-8 -*-
import yaml
import shutil
import random
import argparse
from tqdm import tqdm
from functools import reduce
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import logging
from torch.utils import data
from models import get_model
from utils import get_logger
from tensorboardX import SummaryWriter #change tensorboardX
from dataloaders.dataloaders import *
from tools import *
from pytorch_tools import *
import gc
from prefetch_generator import BackgroundGenerator
import torch.nn.functional as F



# set the logging level to WARNING
logging.basicConfig(level=logging.WARNING)

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'

class DataLoaderX(torch.utils.data.DataLoader):

    def __iter__(self):
        return BackgroundGenerator(super().__iter__())


def add(num1, num2):
    return num1 + num2

def detach_all(contain):
    if isinstance(contain, dict):
        ret = {}
        for k, v in contain.items():
            if hasattr(v, 'grad_fn') and v.grad_fn:
                ret[k] = v.detach()
            else:
                ret[k] = v
    return ret

def dict_to_arr(dict_):
    result = dict_.items()  # .values or .keys can be used here
    data = list(result)
    numpyArray = np.array(data)
    return numpyArray



# @profile(precision=4, stream=open("memory_profiler.log", "w+"))  # memory-profiling precision
def main(cfg, writer, logger, ckptsavedir):

    # Setup seeds
    torch.manual_seed(cfg.get("seed", 33))
    torch.cuda.manual_seed(cfg.get("seed", 33))
    np.random.seed(cfg.get("seed", 33))
    random.seed(cfg.get("seed", 33))
    # Setup device
    device = torch.device(cfg["training"]["device"])
    # Setup Dataloader
    data_path = cfg["data"]["path"]
    batch_size = cfg["training"]["batch_size"]
    epochs = cfg["training"]["epochs"]
    shuffle = cfg['training']['shuffle']
    img_size = cfg["model"]["img_res"]

    # Load dataset

    datas_train, datas_val = make_dataset_for_61cities_train_whole(
        data_path,
        split=[0.8, 0.2, 0.0],
        patch_size= img_size
    )
    train_dataset = UnetDataloader_for_61cities_whole(datas_train[0], datas_train[1], datas_train[2],
                                                augmentations=True, patch_size=img_size)
    val_dataset = UnetDataloader_for_61cities_whole(datas_val[0], datas_val[1], datas_val[2],
                                              augmentations=False, patch_size=img_size)
    traindataloader = DataLoaderX(
        train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=8, pin_memory=True,
        collate_fn=train_dataset.collate_fn)
    evaldataloader = DataLoaderX(
        val_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=8, pin_memory=True,
        collate_fn=val_dataset.collate_fn)

    # Setup Model
    model = get_model(cfg).to(device)


    # print the model
    start_epoch = 0
    resume = cfg["training"]["resume"]
    print(resume)
    if os.path.isfile(resume):
        print("=> loading checkpoint '{}'".format(resume))
        checkpoint = torch.load(resume)
        model.load_state_dict(checkpoint['state_dict'])
        # optimizer.load_state_dict(checkpoint['optimizer'])
        print("=> loaded checkpoint '{}' (epoch {})"
                 .format(resume, checkpoint['epoch']))
        start_epoch = checkpoint['epoch'] + 1
    else:
        print("=> no checkpoint found at resume")
        print("=> Will start from scratch.")

    # get all parameters (model parameters + task dependent log variances)
    params = [p for p in model.parameters()]
    print('Number of model parameters: {}'.format(sum([p.data.nelement() for p in model.parameters()])))
    # optimizer = torch.optim.Adam(params, lr=cfg["training"]["lr"], betas=(0.9, 0.999))
    optimizer = torch.optim.SGD(params, lr=cfg["training"]["lr"], momentum=0.9)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    torch.autograd.set_detect_anomaly(True)
    best_val_loss = 10000
    for epoch in range(epochs - start_epoch):
        epoch = start_epoch + epoch
        adjust_learning_rate(optimizer, epoch)
        print('===========================TRAINING================================')
        # train
        model.train()
        train_loss = list()
        step = 0
        pbar = tqdm(traindataloader)
        for imgs, labels in traindataloader:
            step += 1

            Flag = False
            for item in imgs:
                if item is None:
                    Flag = True
            if Flag:
                continue

            imgs = torch.tensor([item.cpu().detach().numpy() for item in imgs]).to(device)
            labels = torch.tensor([item.cpu().detach().numpy() for item in labels]).to(device)
            # targets = dicts_to_device(targets, device)
            preds = model.forward(imgs)

            loss = compute_loss(preds, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.update()
            pbar.set_description(f'Epoch:{epoch}, train loss total {np.round(loss.cpu().item(), 3)}')
            train_loss.append(loss.cpu().item())
            gc.collect()
        # eval
        print('==========================VALIDATING===============================')
        model.eval()

        with torch.no_grad():
            pbar = tqdm(evaldataloader)
            val_losses = list()
            for imgs, labels in evaldataloader:
                pbar.set_description('Validating---')
                pbar.update()

                Flag = False
                for item in imgs:
                    if item is None:
                        Flag = True
                if Flag:
                    continue

                imgs = torch.tensor([item.cpu().detach().numpy() for item in imgs]).to(device)
                labels = torch.tensor([item.cpu().detach().numpy() for item in labels]).to(device)
                preds = model.forward(imgs)

                val_loss = compute_loss(preds, labels)
                val_loss = val_loss.cpu().item()
                val_losses.append(val_loss)
        print('val loss:', np.nanmean(val_losses))
        if ((best_val_loss - val_loss) > 0.1) and (epoch > 5):
            best_val_loss = val_loss
            savefilename = os.path.join(ckptsavedir, 'Best_finetune_' + str(epoch) + '.tar')
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'train_loss': np.nanmean(train_loss),
                'eval_loss': np.nanmean(val_losses),  # *100
                # 'loss_nos': np.nanmean(loss_nos),
            }, savefilename)
        # scheduler step
        # scheduler.step()

        # save models
        if epoch % 20 == 0: # every five internval
            savefilename = os.path.join(ckptsavedir, 'Step_finetune_' + str(epoch) + '.tar')
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'train_loss': np.nanmean(train_loss),
                'eval_loss': np.nanmean(val_losses),  # *100
                # 'loss_nos': np.nanmean(loss_nos),
            }, savefilename)
        #

        writer.add_scalar('train loss',
                          (np.nanmean(train_loss)),  # average
                          epoch)
        # writer.add_scalar('loss_nos', np.nanmean(loss_nos),  # average
        #                   epoch)
        writer.add_scalar('val loss',
                          (np.nanmean(val_losses)), #average
                          epoch)
        writer.close()

def adjust_learning_rate(optimizer, epoch):
    if epoch <= 80:
        lr = cfg["training"]["lr"]
    elif epoch <=100:
        lr = cfg["training"]["lr"] * np.power(0.5, epoch-80)
    elif epoch <=150:
        lr = cfg["training"]["lr"] * np.power(0.5, 80) * np.power(0.1, epoch-100)
    else:
        lr = cfg["training"]["lr"] * np.power(0.5, 80) * np.power(0.1, 20) * np.power(0.05, epoch-150) # 0.0025 before
    print(lr)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr #added

def get_mask(y):
    mask = y[:,:,:] > 0
    return mask

def mask_zero_region(y, mask):
    y = y[mask]
    return y

def compute_loss(preds, labels):
    # get mask
    preds = preds.squeeze()
    labels = labels.squeeze()
    mask = get_mask(labels)
    y_true_mask = mask_zero_region(labels, mask)
    y_pred_mask = mask_zero_region(preds, mask)
    # mask = labels > 0
    # loss_fn = torch.nn.MSELoss(reduction='mean')
    # loss_all = F.smooth_l1_loss(preds, labels, reduction='mean')
    # loss_buildings = F.smooth_l1_loss(y_pred_mask, y_true_mask, reduction='mean',)
    loss_all = F.mse_loss(preds, labels, reduction='mean')
    loss_buildings =  F.mse_loss(y_pred_mask, y_true_mask, reduction='mean')



    loss = (loss_all + loss_buildings * 4) / 5
    return loss



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="config")
    parser.add_argument(
        "--config",
        nargs="?",
        type=str,
        default="../configs/Unet_61cities.yml",
        help="Configuration file to use",
    )

    args = parser.parse_args()

    with open(args.config) as fp:
        cfg = yaml.load(fp, Loader=yaml.FullLoader)

    logdir = os.path.join("../runs", os.path.basename(args.config)[:-4], "SEASON-T-UNET-Generalized_61MSE_Whole")
    ckptsavedir = os.path.join('../checkpoints', "SEASON-T-UNET-Generalized_61MSE_Whole")
    make_dir(logdir)
    make_dir(ckptsavedir)
    print(logdir)
    writer = SummaryWriter(log_dir=logdir)

    print("RUNDIR: {}".format(logdir))
    shutil.copy(args.config, logdir)

    logger = get_logger(logdir)
    logger.info("here begin the log")

    main(cfg, writer, logger, ckptsavedir)
