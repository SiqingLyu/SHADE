from pathlib import Path
import sys


import torch.utils.data as data
import torch
import os
import numpy as np
from os.path import join
from augmentations.diyaugmentation import my_segmentation_transforms, my_segmentation_transforms_group, my_segmentation_transforms_multi
import random
from Data.ImageProcessor import Images, Labels
from Data.empatches022 import EMPatches
from tools import *
Em = EMPatches()
City_latitudes = np.load(Path(__file__).resolve().parents[1] / 'Data' / 'City_latitudes.npy')  # [name, longtitude, latitude]
City_latitudes = City_latitudes.tolist()
City_dict = {}
for i in range(len(City_latitudes)):
    City_dict[City_latitudes[i][0]] = [float(City_latitudes[i][1]), float(City_latitudes[i][2])]


Test_citynames = ['Jiaxing', 'Nantong', 'Qingdao', 'Shaoxing', 'Shenyang',
             'Wuxi', 'Wuhu', 'Xuzhou', 'Zhuhai', 'Changsha', 'Huizhou', 'Lanzhou', 'Luoyang']  # "Yantai"

def convert_lat_lon_to_geographical_codes(latitude, longitude):
    theta = np.deg2rad(longitude)
    phi = np.deg2rad(latitude)
    g_x = np.sin(theta) * np.cos(phi)
    g_y = np.sin(phi)
    g_z = np.cos(theta) * np.cos(phi)
    return g_x, g_y, g_z


def add_position_info(img_data, lon, lat, patch_size):
    x, y, z= convert_lat_lon_to_geographical_codes(lat, lon)
    position_info = np.zeros((patch_size, patch_size, 3))  # 3 for three-dimensional coordinates
    # position_info = np.zeros((patch_size, patch_size, 2))  #
    position_info[:, :, 0] += x + 1  # make it non-zero
    position_info[:, :, 1] += y + 1
    position_info[:, :, 2] += z + 1
    img_data = np.concatenate((img_data, position_info), axis=2)
    return img_data


def make_dataset(filepath, split=None, patch_size=64):
    if split is None:
        split = [0.7, 0.1, 0.2]
    if not os.path.exists(filepath):
        print(filepath)
        raise ValueError('The path of the dataset does not exist.')
    else:
        file_names = [name for name in os.listdir(join(filepath, 'seasons'))]

    num_samples = len(file_names)
    file_names = np.array(file_names)

    num_train = int(num_samples * split[0])  # the same as floor
    num_val = int(num_samples * split[1])
    num_test = int(num_samples * split[2])

    set_len = num_test + num_val + num_train

    seqpath = join(filepath, f'seq_{patch_size}.txt')
    if os.path.exists(seqpath):
        seq = np.loadtxt(seqpath, delimiter=',')
    else:
        seq = np.random.permutation(set_len)
        np.savetxt(seqpath, seq, fmt='%d', delimiter=',')
    seq = np.array(seq, dtype='int32')

    train = seq[0:num_train]
    val = seq[num_train:(num_train + num_val)]
    test = seq[num_train + num_val: num_train + num_val + num_test]

    names_train = file_names[train]
    names_val = file_names[val]
    names_test = file_names[test]

    return names_train, names_val, names_test


def make_dataset_for_61cities_train(filepath, split=None, patch_size=64):
    if split is None:
        split = [0.7, 0.1, 0.2]
    if not os.path.exists(filepath):
        print(filepath)
        raise ValueError('The path of the dataset does not exist.')
    else:
        # file_names = [name for name in os.listdir(join(filepath, 'Label_bk0_nodata0'))]
        _, file_names = file_name_tif(join(filepath, 'Label_bk0_nodata0'))

    valid_labs = []
    valid_sprs = []
    valid_smrs = []
    valid_fals = []
    valid_wnts = []
    valid_ids = []
    for filename in file_names:
        if filename in Test_citynames:
            continue
        img_id = City_dict[filename]
        lab_path = join(filepath, 'Label_bk0_nodata0', filename+".tif")
        spr_path = join(filepath, 'SSNs_UTM_confirm', 'spring', filename+".tif")
        smr_path = join(filepath, 'SSNs_UTM_confirm', 'summer', filename+".tif")
        fal_path = join(filepath, 'SSNs_UTM_confirm', 'fall', filename+".tif")
        wnt_path = join(filepath, 'SSNs_UTM_confirm', 'winter', filename+".tif")

        lab_data = np.nan_to_num(read_tif(lab_path))
        spr_data = np.nan_to_num(read_tif(spr_path))
        smr_data = np.nan_to_num(read_tif(smr_path))
        fal_data = np.nan_to_num(read_tif(fal_path))
        wnt_data = np.nan_to_num(read_tif(wnt_path))

        lab_patches, indices = Em.extract_patches(lab_data, patchsize=patch_size, overlap=0.1)
        spr_patches, _ = Em.extract_patches(spr_data, patchsize=patch_size, overlap=0.1)
        smr_patches, _ = Em.extract_patches(smr_data, patchsize=patch_size, overlap=0.1)
        fal_patches, _ = Em.extract_patches(fal_data, patchsize=patch_size, overlap=0.1)
        wnt_patches, _ = Em.extract_patches(wnt_data, patchsize=patch_size, overlap=0.1)


        for ll, lab_patch in enumerate(lab_patches):
            # if np.max(lab_patch) == 0:
            if np.max(lab_patch) == 0 or len(lab_patch[lab_patch == 0]) / len(lab_patch[lab_patch >= 0]) > 0.8:

                continue
            else:
                valid_labs.append(lab_patch)
                valid_sprs.append(spr_patches[ll])
                valid_smrs.append(smr_patches[ll])
                valid_fals.append(fal_patches[ll])
                valid_wnts.append(wnt_patches[ll])
                valid_ids.append(img_id)


    valid_labs = np.array(valid_labs)
    valid_sprs = np.array(valid_sprs)
    valid_smrs = np.array(valid_smrs)
    valid_fals = np.array(valid_fals)
    valid_wnts = np.array(valid_wnts)
    valid_ids = np.array(valid_ids)

    num_samples = len(valid_labs)

    num_train = int(num_samples * split[0])  # the same as floor
    num_val = int(num_samples * split[1])
    num_test = int(num_samples * split[2])

    set_len = num_test + num_val + num_train

    seqpath = join(filepath, f'seq_{patch_size}_0p2Thd.txt')
    if os.path.exists(seqpath):
        seq = np.loadtxt(seqpath, delimiter=',')
    else:
        seq = np.random.permutation(set_len)
        np.savetxt(seqpath, seq, fmt='%d', delimiter=',')
        # os.remove(seqpath)

    # seq = np.random.permutation(set_len)
    # seq = np.random.permutation(num_samples)
    # np.savetxt(seqpath, seq, fmt='%d', delimiter=',')
    seq = np.array(seq, dtype='int32')

    train = seq[0:num_train]
    val = seq[num_train:(num_train + num_val)]

    datas_train = [valid_labs[train], valid_sprs[train], valid_smrs[train], valid_fals[train], valid_wnts[train], valid_ids[train]]
    datas_val = [valid_labs[val], valid_sprs[val], valid_smrs[val], valid_fals[val], valid_wnts[val], valid_ids[val]]

    return datas_train, datas_val

def make_dataset_for_61cities_test(filepath, filename, split=None, patch_size=64):
    if split is None:
        split = [0.0, 1.0, 0.0]
    if not os.path.exists(filepath):
        print(filepath)
        raise ValueError('The path of the dataset does not exist.')
    else:
        # file_names = [name for name in os.listdir(join(filepath, 'Label_bk0_nodata0'))]
        _, file_names = file_name_tif(join(filepath, 'Label_bk0_nodata0'))

    if filename not in Test_citynames:
        return None, None, None, None
    img_id = City_dict[filename]
    lab_path = join(filepath, 'Label_bk0_nodata0', filename + ".tif")
    spr_path = join(filepath, 'SSNs_UTM_confirm', 'spring', filename + ".tif")
    smr_path = join(filepath, 'SSNs_UTM_confirm', 'summer', filename + ".tif")
    fal_path = join(filepath, 'SSNs_UTM_confirm', 'fall', filename + ".tif")
    wnt_path = join(filepath, 'SSNs_UTM_confirm', 'winter', filename + ".tif")

    lab_data = np.nan_to_num(read_tif(lab_path))
    spr_data = np.nan_to_num(read_tif(spr_path))
    smr_data = np.nan_to_num(read_tif(smr_path))
    fal_data = np.nan_to_num(read_tif(fal_path))
    wnt_data = np.nan_to_num(read_tif(wnt_path))

    lab_patches, indices = Em.extract_patches(lab_data, patchsize=patch_size, overlap=0.1)
    spr_patches, _ = Em.extract_patches(spr_data, patchsize=patch_size, overlap=0.1)
    smr_patches, _ = Em.extract_patches(smr_data, patchsize=patch_size, overlap=0.1)
    fal_patches, _ = Em.extract_patches(fal_data, patchsize=patch_size, overlap=0.1)
    wnt_patches, _ = Em.extract_patches(wnt_data, patchsize=patch_size, overlap=0.1)

    valid_labs = np.array(lab_patches)
    valid_sprs = np.array(spr_patches)
    valid_smrs = np.array(smr_patches)
    valid_fals = np.array(fal_patches)
    valid_wnts = np.array(wnt_patches)



    datas_val = [valid_labs, valid_sprs, valid_smrs, valid_fals, valid_wnts, indices]

    return datas_val, lab_data.shape[0], lab_data.shape[1], img_id


def make_dataset_for_61cities_train_whole(filepath, split=None, patch_size=64):
    if split is None:
        split = [0.7, 0.1, 0.2]
    if not os.path.exists(filepath):
        print(filepath)
        raise ValueError('The path of the dataset does not exist.')
    else:
        # file_names = [name for name in os.listdir(join(filepath, 'Label_bk0_nodata0'))]
        _, file_names = file_name_tif(join(filepath, 'Label_bk0_nodata0'))

    valid_labs = []
    valid_alls = []
    # valid_sprs = []
    # valid_smrs = []
    # valid_fals = []
    # valid_wnts = []
    valid_ids = []
    for filename in file_names:
        img_id = City_dict[filename]
        lab_path = join(filepath, 'Label_bk0_nodata0', filename+".tif")
        all_path = join(filepath, 'SSNs_UTM_confirm', 'all', filename+".tif")
        # spr_path = join(filepath, 'SSNs_UTM_confirm', 'spring', filename+".tif")
        # smr_path = join(filepath, 'SSNs_UTM_confirm', 'summer', filename+".tif")
        # fal_path = join(filepath, 'SSNs_UTM_confirm', 'fall', filename+".tif")
        # wnt_path = join(filepath, 'SSNs_UTM_confirm', 'winter', filename+".tif")

        lab_data = read_tif(lab_path)
        all_data = read_tif(all_path)
        # spr_data = read_tif(spr_path)
        # smr_data = read_tif(smr_path)
        # fal_data = read_tif(fal_path)
        # wnt_data = read_tif(wnt_path)

        lab_patches, indices = Em.extract_patches(lab_data, patchsize=patch_size, overlap=0.1)
        all_patches, _ = Em.extract_patches(all_data, patchsize=patch_size, overlap=0.1)

        # spr_patches, _ = Em.extract_patches(spr_data, patchsize=patch_size, overlap=0.1)
        # smr_patches, _ = Em.extract_patches(smr_data, patchsize=patch_size, overlap=0.1)
        # fal_patches, _ = Em.extract_patches(fal_data, patchsize=patch_size, overlap=0.1)
        # wnt_patches, _ = Em.extract_patches(wnt_data, patchsize=patch_size, overlap=0.1)


        for ll, lab_patch in enumerate(lab_patches):
            if np.max(lab_patch) == 0:
                continue
            else:
                valid_labs.append(lab_patch)
                valid_alls.append(all_patches[ll])
                # valid_sprs.append(spr_patches[ll])
                # valid_smrs.append(smr_patches[ll])
                # valid_fals.append(fal_patches[ll])
                # valid_wnts.append(wnt_patches[ll])
                valid_ids.append(img_id)


    valid_labs = np.array(valid_labs)
    valid_alls = np.array(valid_alls)
    # valid_sprs = np.array(valid_sprs)
    # valid_smrs = np.array(valid_smrs)
    # valid_fals = np.array(valid_fals)
    # valid_wnts = np.array(valid_wnts)
    valid_ids = np.array(valid_ids)

    num_samples = len(valid_labs)

    num_train = int(num_samples * split[0])  # the same as floor
    num_val = int(num_samples * split[1])
    num_test = int(num_samples * split[2])

    set_len = num_test + num_val + num_train

    seqpath = join(filepath, f'seq_{patch_size}.txt')
    if os.path.exists(seqpath):
        seq = np.loadtxt(seqpath, delimiter=',')
    else:
        seq = np.random.permutation(set_len)
        np.savetxt(seqpath, seq, fmt='%d', delimiter=',')
    seq = np.array(seq, dtype='int32')

    train = seq[0:num_train]
    val = seq[num_train:(num_train + num_val)]

    datas_train = [valid_labs[train], valid_alls[train], valid_ids[train]]
    datas_val = [valid_labs[val], valid_alls[val], valid_ids[val]]

    return datas_train, datas_val




class UnetDataloader(data.Dataset):
    def __init__(self, file_names, imgroot,
                 augmentations=False,  patch_size=64, value_mode='mean',
                 ignore_nodata=False, is_train=False):
        super(UnetDataloader, self).__init__()
        self.file_names = file_names
        self.imgroot = imgroot
        self.patch_size = patch_size
        self.augmentations = augmentations
        self.value_mode = value_mode
        self.ignore_nodata = ignore_nodata
        self.is_train = is_train
        self.data_folder = None

    def get_data_for_year(self, index, random_num=0.5, angle_int=5):

        self.data_folder = self.imgroot
        filename_ = self.file_names[index]

        season_path = os.path.join(self.data_folder, "seasons", filename_)
        img_T = read_tif(season_path)
        if img_T.shape[1] != self.patch_size or img_T.shape[2] != self.patch_size:
            # print(img_T.shape)
            return None, None

        nos_path = os.path.join(self.data_folder, "NoS", filename_)
        NoS = read_tif(nos_path)
        if NoS.shape[0] != self.patch_size or NoS.shape[1] != self.patch_size:
            # print(NoS.shape)
            return None, None
        # ------------ Body: NoS labels of SEASON-T ------------

        if self.augmentations:
            image_list, lable_list = my_segmentation_transforms_group(image_list=[img_T],
                                                                      label_list=[NoS],
                                                                      random_num=random_num,
                                                                      angle_int=angle_int)
            NoS = lable_list
            img_T = image_list[0]

        assert (np.isnan(img_T)).any() is not True, 'NaN in Data!'

        img_T = img_T.transpose(0, 3, 1, 2)  # season C H W
        img_T = img_T.reshape(img_T.shape[0] * img_T.shape[1], img_T.shape[2], img_T.shape[3])
        img_T = torch.tensor(img_T.copy(), dtype=torch.float)
        label_data = np.expand_dims(NoS, axis=0).astype(np.float)
        label = torch.tensor(label_data.copy(), dtype=torch.float, requires_grad=True)
        return img_T, label

    def __getitem__(self, index):
        random_num = random.random()
        angle_int = np.random.randint(11)

        img_T, label = self.get_data_for_year(index, random_num=random_num, angle_int=angle_int)

        # if self.is_train:
        #     img_T_C, target_C, img_A_C, label_C = self.get_data_for_year(index, changed_=True, random_num=random_num,
        #                                                                  angle_int=angle_int, target_need=False)

            # return img_T, target, img_A, label, img_T_C, target, img_A_C, label_C
        return img_T, label

    def __len__(self):
        return len(self.file_names)

    def collate_fn(self, batch):
        img_T_list, lab_list = [], []
        for img_T, label in batch:
            img_T_list.append(img_T)
            lab_list.append(label)
        return img_T_list, lab_list



class UnetDataloader_for_whole(data.Dataset):
    def __init__(self, file_names, imgroot,
                 augmentations=False,  patch_size=64, value_mode='mean',
                 ignore_nodata=False, is_train=False):
        super(UnetDataloader_for_whole, self).__init__()
        self.file_names = file_names
        self.imgroot = imgroot
        self.patch_size = patch_size
        self.augmentations = augmentations
        self.value_mode = value_mode
        self.ignore_nodata = ignore_nodata
        self.is_train = is_train
        self.data_folder = None

    def get_data_for_year(self, index, random_num=0.5, angle_int=5):

        self.data_folder = self.imgroot
        filename_ = self.file_names[index]

        whole_path = os.path.join(self.data_folder, "all", filename_)
        img_T = read_tif(whole_path).astype(np.float32)
        if img_T.shape[0] != self.patch_size or img_T.shape[1] != self.patch_size:
            # print(img_T.shape)
            return None, None

        nos_path = os.path.join(self.data_folder, "NoS", filename_)
        NoS = read_tif(nos_path)
        if NoS.shape[0] != self.patch_size or NoS.shape[1] != self.patch_size:
            # print(NoS.shape)
            return None, None
        # ------------ Body: NoS labels of SEASON-T ------------

        if self.augmentations:
            image_list, lable_list = my_segmentation_transforms_group(image_list=[img_T],
                                                                      label_list=[NoS],
                                                                      random_num=random_num,
                                                                      angle_int=angle_int)
            NoS = lable_list[0]
            img_T = image_list[0]

        assert (np.isnan(img_T)).any() is not True, 'NaN in Data!'

        img_T = img_T.transpose(2, 0, 1)  # season C H W
        # img_T = img_T.reshape(img_T.shape[0] * img_T.shape[1], img_T.shape[2], img_T.shape[3])
        img_T = torch.tensor(img_T.copy(), dtype=torch.float)
        label_data = np.expand_dims(NoS, axis=0).astype(np.float)
        label = torch.tensor(label_data.copy(), dtype=torch.float, requires_grad=True)
        return img_T, label

    def __getitem__(self, index):
        random_num = random.random()
        angle_int = np.random.randint(11)

        img_T, label = self.get_data_for_year(index, random_num=random_num, angle_int=angle_int)

        # if self.is_train:
        #     img_T_C, target_C, img_A_C, label_C = self.get_data_for_year(index, changed_=True, random_num=random_num,
        #                                                                  angle_int=angle_int, target_need=False)

            # return img_T, target, img_A, label, img_T_C, target, img_A_C, label_C
        return img_T, label

    def __len__(self):
        return len(self.file_names)

    def collate_fn(self, batch):
        img_T_list, lab_list = [], []
        for img_T, label in batch:
            img_T_list.append(img_T)
            lab_list.append(label)
        return img_T_list, lab_list



class UnetDataloader_for_61cities(data.Dataset):
    def __init__(self, lab_patches, spr_patches, smr_patches, fal_patches, wnt_patches, image_ids,
                 augmentations=False, patch_size=64):  # data loader #params nrange
        super(UnetDataloader_for_61cities, self).__init__()
        self.image_ids = image_ids
        self.lab_patches = lab_patches
        self.spr_patches = spr_patches
        self.smr_patches = smr_patches
        self.fal_patches = fal_patches
        self.wnt_patches = wnt_patches
        self.augmentations = augmentations
        self.patch_size = patch_size

    def __getitem__(self, index):

        image_id = self.image_ids[index]

        lab_img = Labels(lab_data=self.lab_patches[index])
        lab = lab_img.img_data


        spr_img = Images(img_data=self.spr_patches[index])
        spr_img.normalize(method='mean_std')
        spr_img.img_data = add_position_info(spr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        spr_img.add_season_info(season='spring')
        # spr = spr_img.img_data[np.newaxis, :, :, :]
        spr = spr_img.img_data

        smr_img = Images(img_data=self.smr_patches[index])
        smr_img.normalize(method='mean_std')
        smr_img.img_data = add_position_info(smr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        smr_img.add_season_info(season='summer')
        # smr = smr_img.img_data[np.newaxis, :, :, :]
        smr = smr_img.img_data

        fal_img = Images(img_data=self.fal_patches[index])
        fal_img.normalize(method='mean_std')
        fal_img.img_data = add_position_info(fal_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        fal_img.add_season_info(season='autumn')
        # fal = fal_img.img_data[np.newaxis, :, :, :]
        fal = fal_img.img_data

        wnt_img = Images(img_data=self.wnt_patches[index])
        wnt_img.normalize(method='mean_std')
        wnt_img.img_data = add_position_info(wnt_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        wnt_img.add_season_info(season='winter')
        # wnt = wnt_img.img_data[np.newaxis, :, :, :]
        wnt = wnt_img.img_data

        if self.augmentations:
            imgs = [spr, smr, fal, wnt]
            imgs, lab = my_segmentation_transforms_multi(imgs, lab)
            spr, smr, fal, wnt = imgs
        img = np.concatenate((spr[np.newaxis, :, :, :],
                              smr[np.newaxis, :, :, :],
                              fal[np.newaxis, :, :, :],
                              wnt[np.newaxis, :, :, :]), axis=0)

        assert (np.isnan(img)).any() is not True, 'NaN in Data!'
        img = img.transpose(0, 3, 1, 2)
        img = img.reshape(img.shape[0] * img.shape[1],  img.shape[2], img.shape[3])
        img = torch.tensor(img.copy(), dtype=torch.float)
        label_data = np.expand_dims(lab, axis=0).astype(np.float)
        label = torch.tensor(label_data.copy(), dtype=torch.float, requires_grad=True)

        return img, label

    def __len__(self):
        return len(self.lab_patches)

    def collate_fn(self, batch):
        img_list, lab_list = [], []
        for img, lab in batch:
            img_list.append(img)
            lab_list.append(lab)
        return img_list, lab_list


class UnetDataloader_for_61cities_Test(data.Dataset):
    def __init__(self, lab_patches, spr_patches, smr_patches, fal_patches, wnt_patches, image_indices, image_id,
                 augmentations=False, patch_size=64):  # data loader #params nrange
        super(UnetDataloader_for_61cities_Test, self).__init__()
        self.image_id = image_id
        self.image_indices = image_indices
        self.lab_patches = lab_patches
        self.spr_patches = spr_patches
        self.smr_patches = smr_patches
        self.fal_patches = fal_patches
        self.wnt_patches = wnt_patches
        self.augmentations = augmentations
        self.patch_size = patch_size

    def __getitem__(self, index):

        image_id = self.image_id
        image_index = self.image_indices[index]

        # lab_img = Labels(lab_data=self.lab_patches[index])
        # lab = lab_img.img_data


        spr_img = Images(img_data=self.spr_patches[index])
        spr_img.normalize(method='mean_std')
        spr_img.img_data = add_position_info(spr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        spr_img.add_season_info(season='spring')
        # spr = spr_img.img_data[np.newaxis, :, :, :]
        spr = spr_img.img_data

        smr_img = Images(img_data=self.smr_patches[index])
        smr_img.normalize(method='mean_std')
        smr_img.img_data = add_position_info(smr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        smr_img.add_season_info(season='summer')
        # smr = smr_img.img_data[np.newaxis, :, :, :]
        smr = smr_img.img_data

        fal_img = Images(img_data=self.fal_patches[index])
        fal_img.normalize(method='mean_std')
        fal_img.img_data = add_position_info(fal_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        fal_img.add_season_info(season='autumn')
        # fal = fal_img.img_data[np.newaxis, :, :, :]
        fal = fal_img.img_data

        wnt_img = Images(img_data=self.wnt_patches[index])
        wnt_img.normalize(method='mean_std')
        wnt_img.img_data = add_position_info(wnt_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        wnt_img.add_season_info(season='winter')
        # wnt = wnt_img.img_data[np.newaxis, :, :, :]
        wnt = wnt_img.img_data

        img = np.concatenate((spr[np.newaxis, :, :, :],
                              smr[np.newaxis, :, :, :],
                              fal[np.newaxis, :, :, :],
                              wnt[np.newaxis, :, :, :]), axis=0)

        assert (np.isnan(img)).any() is not True, 'NaN in Data!'
        img = img.transpose(0, 3, 1, 2)
        img = img.reshape(img.shape[0] * img.shape[1],  img.shape[2], img.shape[3])
        img = torch.tensor(img.copy(), dtype=torch.float)
        # label_data = np.expand_dims(lab, axis=0).astype(np.float)
        # label = torch.tensor(label_data.copy(), dtype=torch.float, requires_grad=True)

        return img, image_index

    def __len__(self):
        return len(self.lab_patches)

    def collate_fn(self, batch):
        img_list, idx_list = [], []
        for img, index_ in batch:
            img_list.append(img)
            idx_list.append(index_)
        return img_list, idx_list


class UnetDataloader_for_61cities_whole(data.Dataset):
    def __init__(self, lab_patches, all_patches, image_ids,
                 augmentations=False, patch_size=64):  # data loader #params nrange
        super(UnetDataloader_for_61cities_whole, self).__init__()
        self.image_ids = image_ids
        self.lab_patches = lab_patches
        self.all_patches = all_patches
        # self.spr_patches = spr_patches
        # self.smr_patches = smr_patches
        # self.fal_patches = fal_patches
        # self.wnt_patches = wnt_patches
        self.augmentations = augmentations
        self.patch_size = patch_size

    def __getitem__(self, index):

        # image_id = self.image_ids[index]

        lab_img = Labels(lab_data=self.lab_patches[index])
        lab = lab_img.img_data

        all_img = Images(img_data=self.all_patches[index])
        all_img.normalize(method='mean_std')
        img = all_img.img_data

        if self.augmentations:
            img, lab = my_segmentation_transforms(img, lab)

        assert (np.isnan(img)).any() is not True, 'NaN in Data!'
        img = img.transpose(2, 0, 1)
        img = torch.tensor(img.copy(), dtype=torch.float)
        label_data = np.expand_dims(lab, axis=0).astype(np.float)
        label = torch.tensor(label_data.copy(), dtype=torch.float, requires_grad=True)

        return img, label

    def __len__(self):
        return len(self.lab_patches)

    def collate_fn(self, batch):
        img_list, lab_list = [], []
        for img, lab in batch:
            img_list.append(img)
            lab_list.append(lab)
        return img_list, lab_list
