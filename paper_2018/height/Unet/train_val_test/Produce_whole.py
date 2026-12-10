'''
Training of the three-branch U-Net model (image, season and VV/VH branches).


'''
import numpy as np
import yaml
import shutil
import argparse
from tqdm import tqdm
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imagecodecs._imcd
import imagecodecs._shared
import gc
from torch.utils import data
from models import get_model
from utils import get_logger
from tensorboardX import SummaryWriter #change tensorboardX
from dataloaders.dataloader_national import *
from tools import *
from pytorch_tools import *
import random
import cv2
from prefetch_generator import BackgroundGenerator

os.environ['CUDA_VISIBLE_DEVICES'] = '1'  # must be the same device with training

# class DataLoaderX(torch.utils.data.DataLoader):
#
#     def __iter__(self):
#         return BackgroundGenerator(super().__iter__())

def add(num1, num2):
    return num1 + num2


def produce(cfg, test_data_folder, save_folder, from_I=0):

    # Setup seeds
    torch.manual_seed(cfg.get("seed", 1337))
    torch.cuda.manual_seed(cfg.get("seed", 1337))
    np.random.seed(cfg.get("seed", 1337))
    random.seed(cfg.get("seed", 1337))
    # Setup device
    device = torch.device(cfg["training"]["device"])
    # Setup Dataloader
    # data_path = cfg["data"]["test_path"]
    batch_size = cfg["training"]["batch_size"]
    # epochs = cfg["training"]["epochs"]
    make_dir(cfg["savepath"])
    # buffer_assist = cfg['data']['buffer_assist']
    # supervision = cfg['training']['supervision']
    patch_size = cfg["data"]["img_rows"]
    file_paths, file_names = file_name_tif(os.path.join(test_data_folder))
    model = get_model(cfg).to(device)
    resume = cfg["test"]["resume"]
    if os.path.isfile(resume):
        print("=> loading checkpoint '{}'".format(resume))
        checkpoint = torch.load(resume)
        model.load_state_dict(checkpoint['state_dict'])
        # optimizer.load_state_dict(checkpoint['optimizer'])
        print("=> loaded checkpoint '{}' (epoch {})"
                 .format(resume, checkpoint['epoch']))
        start_epoch = checkpoint['epoch']
    else:
        raise FileNotFoundError("Set test.resume to the downloaded production checkpoint before inference.")
    model.eval()


    # invalid_files = ["101.0_22.8", "101.0_35.3", "102.0_22.3", "104.0_33.3", "105.0_26.8", "105.5_41.3", "100.0_28.8", "87.0_47.8"]
    # start_flag = False
    print(len(file_paths))
    # for ii in range(1700, len(file_paths)):
    for ii in range(from_I, len(file_paths)):
    # for ii in range(0, 1000):

        filename = file_names[ii].replace("p", ".")
        # if filename in ["Sentinel2_2022_109.5_25.8"]:
        #     continue
        # if filename not in dead_files:
        #     continue
        # if filename in invalid_files:
        #     continue
        # if filename not in valid_files:
        #     continue
        # print(filename)
        # if filename == "99.5_41.8":
        #     start_flag = True
        #     # continue
        # if not start_flag:
        #     # print(file_paths[ii])
        #     continue

        save_file = os.path.join(save_folder, filename+".tif")
        print(save_file)
        if os.path.isfile(save_file):
            print(save_file + "Already exists, skipping.")
            continue

        img_patches, indices, rows, cols = make_dataset_for_produce_wholeyear(test_data_folder,
                                                                                     filename=filename,
                                                                                     patch_size=patch_size)
        if img_patches is None:
            # invalid_files.append(filename)
            # write_json("./Invalid_filenames_1000.json", invalid_files)
            continue

        last_patch_index = (rows-patch_size, rows, cols-patch_size, cols)
        dataset_tmp = UnetDataloader_for_produce_wholeyear(img_patches, indices, filename,
                                                     augmentations=False)
        dataloader_tmp = torch.utils.data.DataLoader(
            dataset_tmp, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True,
            collate_fn=dataset_tmp.collate_fn)
        pred_img_patches = []
        patch_indices_all = []
        # model.eval()
        with torch.no_grad():
            pbar = tqdm(dataloader_tmp)
            for imgs, patch_indices in dataloader_tmp:
                torch.cuda.empty_cache()
                pbar.set_description(f'Producing {filename}---')
                pbar.update()
                imgs = torch.tensor([item.cpu().detach().numpy() for item in imgs]).to(device)
                pred_patches = model.forward(imgs)
                pred_patches = pred_patches.squeeze()
                pred_patches = pred_patches.cpu().detach().numpy()
                if len(pred_patches.shape) == 2:
                    pred_img_patches.append(pred_patches)
                else:
                    pred_img_patches += list(pred_patches)
                patch_indices_all += patch_indices
                # for pred_s, index_s in zip(pred_patch, patch_indices):
                #     print(pred_s.shape, index_s)
        if len(patch_indices_all) == 0:
            print("No patches found, skipping.")
            continue
        if patch_indices_all[-1] != last_patch_index:
            pred_img_patches.append(np.zeros((1, 1)))
            patch_indices_all.append((rows-1, rows, cols-1, cols))

        pred_img = EMPatches().merge_patches(pred_img_patches, patch_indices_all, mode="max")
        pred_img = np.round(pred_img).astype(np.uint8)
        # pred_img[fusion == 0] = 0
        # print(pred_img.shape,  np.max(pred_img), np.min(pred_img))
        cv2.imwrite(save_file, pred_img)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="config")
    year = 2018
    parser.add_argument(
        "--config",
        nargs="?",
        type=str,
        default="../configs/Unet_61cities.yml",
        help="Configuration file to use",
    )
    parser.add_argument(
        "--test_folder",
        nargs="?",
        type=str,
        default=f"../inputs/2018/all",
        help="test data folder",
    )
    parser.add_argument(
        "--save_folder",
        nargs="?",
        type=str,
        default=f"../outputs/2018",
        help="save data folder",
    )
    parser.add_argument(
        "--from_idx",
        nargs="?",
        type=int,
        default=0,
    )


    args = parser.parse_args()
    make_dir(args.save_folder)

    with open(args.config) as fp:
        cfg = yaml.load(fp, Loader=yaml.FullLoader)


    produce(cfg, args.test_folder, args.save_folder, args.from_idx)
