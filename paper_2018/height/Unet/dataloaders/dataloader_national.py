import torch.utils.data as data
import torch
from Data.LabelTargetProcessor import LabelTarget
import os
import numpy as np
from os.path import join
from Data.ImageProcessor import Images, Labels
from tools import read_tif
from Data.empatches022 import EMPatches
Em = EMPatches()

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

def make_dataset_for_produce(filepath, filename, patch_size=64):
    '''
    :param filepath: the root dir of img, lab and ssn
    :return: img, lab
    '''
    if not os.path.exists(filepath):
        raise ValueError('The path of the dataset does not exist.')
    else:
        img = join(filepath, 'all', filename + ".tif")

        lab = join(filepath, 'fusion', filename.replace(".", "p") + ".tif")

        spr = join(filepath, 'spring', filename + ".tif")
        smr = join(filepath, 'summer', filename + ".tif")
        fal = join(filepath, 'autumn', filename + ".tif")
        wnt = join(filepath, 'winter', filename + ".tif")
        # NoS = join(filepath, 'NoS', filename + ".tif")

    try:
        img_ = read_tif(img)
        lab_ = read_tif(lab)
        lab_[lab_>=255] = 0
        # lab_[lab_<=1] = 0
        spr_ = read_tif(spr)
        smr_ = read_tif(smr)
        fal_ = read_tif(fal)
        wnt_ = read_tif(wnt)
        # if os.path.exists(NoS):
        #     nos_ = read_tif(NoS)
        #     lab_ = np.where((nos_ > 0) & (nos_ < 255), nos_, lab_)
        if np.max(lab_) == 0:
            return None, None, None, None, None, None, None, None, None, None

    except OSError as e:
        print(filepath + "is not valid")
        return None, None, None, None, None, None, None, None, None, None


    lab_patches, indices = Em.extract_patches(lab_, patchsize=patch_size, overlap=0.1)
    img_patches, _ = Em.extract_patches(img_, patchsize=patch_size, overlap=0.1)
    spr_patches, _ = Em.extract_patches(spr_, patchsize=patch_size, overlap=0.1)
    smr_patches, _ = Em.extract_patches(smr_, patchsize=patch_size, overlap=0.1)
    fal_patches, _ = Em.extract_patches(fal_, patchsize=patch_size, overlap=0.1)
    wnt_patches, _ = Em.extract_patches(wnt_, patchsize=patch_size, overlap=0.1)


    valid_labs = []
    valid_imgs = []
    valid_sprs = []
    valid_smrs = []
    valid_fals = []
    valid_wnts = []
    valid_indices = []
    for ll, lab_patch in enumerate(lab_patches):
        if np.max(lab_patch) == 0:
            continue
        else:
            valid_labs.append(lab_patch)
            valid_imgs.append(img_patches[ll])
            valid_sprs.append(spr_patches[ll])
            valid_smrs.append(smr_patches[ll])
            valid_fals.append(fal_patches[ll])
            valid_wnts.append(wnt_patches[ll])
            valid_indices.append(indices[ll])


    return valid_imgs, valid_labs, valid_sprs, valid_smrs, valid_fals, valid_wnts, valid_indices, lab_.shape[0], lab_.shape[1], lab_


def make_dataset_for_Whole(filepath, filename, patch_size=64):
    '''
    :param filepath: the root dir of img, lab and ssn
    :return: img, lab
    '''
    if not os.path.exists(filepath):
        raise ValueError('The path of the dataset does not exist.')
    else:
        img = join(filepath, 'all', filename + ".tif")

        lab = join(filepath, 'fusion', filename.replace(".", "p") + ".tif")

        # spr = join(filepath, 'spring', filename + ".tif")
        # smr = join(filepath, 'summer', filename + ".tif")
        # fal = join(filepath, 'autumn', filename + ".tif")
        # wnt = join(filepath, 'winter', filename + ".tif")
        # NoS = join(filepath, 'NoS', filename + ".tif")

    try:
        img_ = read_tif(img)
        lab_ = read_tif(lab)
        lab_[lab_>=255] = 0
        # lab_[lab_<=1] = 0
        # spr_ = read_tif(spr)
        # smr_ = read_tif(smr)
        # fal_ = read_tif(fal)
        # wnt_ = read_tif(wnt)
        # if os.path.exists(NoS):
        #     nos_ = read_tif(NoS)
        #     lab_ = np.where((nos_ > 0) & (nos_ < 255), nos_, lab_)
        if np.max(lab_) == 0:
            return None, None, None, None, None, None

    except OSError as e:
        print(filepath + "is not valid")
        return None, None, None, None, None, None


    lab_patches, indices = Em.extract_patches(lab_, patchsize=patch_size, overlap=0.1)
    img_patches, _ = Em.extract_patches(img_, patchsize=patch_size, overlap=0.1)
    # spr_patches, _ = Em.extract_patches(spr_, patchsize=patch_size, overlap=0.1)
    # smr_patches, _ = Em.extract_patches(smr_, patchsize=patch_size, overlap=0.1)
    # fal_patches, _ = Em.extract_patches(fal_, patchsize=patch_size, overlap=0.1)
    # wnt_patches, _ = Em.extract_patches(wnt_, patchsize=patch_size, overlap=0.1)


    valid_labs = []
    valid_imgs = []
    # valid_sprs = []
    # valid_smrs = []
    # valid_fals = []
    # valid_wnts = []
    valid_indices = []
    for ll, lab_patch in enumerate(lab_patches):
        if np.max(lab_patch) == 0:
            continue
        else:
            valid_labs.append(lab_patch)
            valid_imgs.append(img_patches[ll])
            # valid_sprs.append(spr_patches[ll])
            # valid_smrs.append(smr_patches[ll])
            # valid_fals.append(fal_patches[ll])
            # valid_wnts.append(wnt_patches[ll])
            valid_indices.append(indices[ll])


    return valid_imgs, valid_labs, valid_indices, lab_.shape[0], lab_.shape[1], lab_

def make_dataset_for_produce_wholeyear(filepath, filename, patch_size=64):
    '''
    :param filepath: the root dir of img, lab and ssn
    :return: img, lab
    '''
    if not os.path.exists(filepath):
        raise ValueError('The path of the dataset does not exist.')
    else:
        img = join(filepath, filename + ".tif")
        # lab = join(filepath, 'cbra', filename.replace(".", "p") + ".tif")


    try:
        # img_ = np.nan_to_num(read_tif(img)).transpose(1,2,0)
        img_ = np.nan_to_num(read_tif(img))
        if img_.shape[2] != 4:
            img_ = img_.transpose(1,2,0)
        # print(img_.shape , "========================")
        # lab_ = read_tif(lab)
        # lab_[lab_>255] = 0
        # lab_[lab_<1] = 0

    except OSError as e:
        print(filepath + "is not valid")
        return None, None, None, None


    # lab_patches, indices = Em.extract_patches(lab_, patchsize=patch_size, overlap=0.1)
    img_patches, indices = Em.extract_patches(img_, patchsize=patch_size, overlap=0.1)

    rows, cols = img_.shape[0], img_.shape[1]

    # valid_imgs = []
    # valid_indices = []
    # for ll in range(len(indices)):
    #   lab_patch = lab_patches[ll]
    #   if np.max(lab_patch) == 0:
    #     continue
    #   else:
    #     # valid_labs.append(lab_patch)
    #     valid_imgs.append(img_patches[ll])
    #     valid_indices.append(indices[ll])


    return img_patches, indices, rows, cols


class UnetDataloader_for_produce_wholeyear(data.Dataset):
    def __init__(self, img_patches, indices, filename_,
                 augmentations=False, patch_size=64):  # data loader #params nrange
        super(UnetDataloader_for_produce_wholeyear, self).__init__()
        self.filename_ = filename_
        self.indices = indices
        self.img_patches = img_patches

        self.augmentations = augmentations
        self.patch_size = patch_size

    def __getitem__(self, index):

        # image_id = [float(self.filename_.split("_")[-2]),
        #             float(self.filename_.split("_")[-1]),
        #             int(self.indices[index][0]),
        #             int(self.indices[index][2]),
        #             ]

        patch_index = self.indices[index]

        all_img = Images(img_data=self.img_patches[index])
        all_img.normalize(method='mean_std')
        img = all_img.img_data
        # print(img.shape)

        assert (np.isnan(img)).any() is not True, 'NaN in Data!'
        img = img.transpose(2, 0, 1)
        img = torch.tensor(img.copy(), dtype=torch.float)

        return img, patch_index

    def __len__(self):
        return len(self.img_patches)

    def collate_fn(self, batch):
        img_list, index_list = [], []
        for img, patch_index in batch:
            img_list.append(img)
            index_list.append(patch_index)
        return img_list, index_list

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

        return img_T, label

    def __len__(self):
        return len(self.file_names)

    def collate_fn(self, batch):
        img_T_list, lab_list = [], []
        for img_T, label in batch:
            img_T_list.append(img_T)
            lab_list.append(label)
        return img_T_list, lab_list

class UnetDataloader_for_produce(data.Dataset):
    def __init__(self, img_patches, lab_patches, spr_patches, smr_patches, fal_patches, wnt_patches, indices, filename_,
                 augmentations=False, patch_size=64):  # data loader #params nrange
        super(UnetDataloader_for_produce, self).__init__()
        self.filename_ = filename_
        self.indices = indices
        self.img_patches = img_patches
        self.lab_patches = lab_patches
        self.spr_patches = spr_patches
        self.smr_patches = smr_patches
        self.fal_patches = fal_patches
        self.wnt_patches = wnt_patches
        self.augmentations = augmentations
        self.patch_size = patch_size

    def __getitem__(self, index):

        image_id = [float(self.filename_.split("_")[0]),
                    float(self.filename_.split("_")[1]),
                    int(self.indices[index][0]),
                    int(self.indices[index][2]),
                    ]

        patch_index = self.indices[index]
        # lab_img = Labels(lab_data=self.lab_patches[index])
        # lab = lab_img.img_data


        spr_img = Images(img_data=self.spr_patches[index])
        spr_img.normalize(method='mean_std')
        spr_img.img_data = add_position_info(spr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        spr_img.add_season_info(season='spring')
        spr = spr_img.img_data[np.newaxis, :, :, :]

        smr_img = Images(img_data=self.smr_patches[index])
        smr_img.normalize(method='mean_std')
        smr_img.img_data = add_position_info(smr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        smr_img.add_season_info(season='summer')
        smr = smr_img.img_data[np.newaxis, :, :, :]

        fal_img = Images(img_data=self.fal_patches[index])
        fal_img.normalize(method='mean_std')
        fal_img.img_data = add_position_info(fal_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        fal_img.add_season_info(season='autumn')
        fal = fal_img.img_data[np.newaxis, :, :, :]

        wnt_img = Images(img_data=self.wnt_patches[index])
        wnt_img.normalize(method='mean_std')
        wnt_img.img_data = add_position_info(wnt_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        wnt_img.add_season_info(season='winter')
        wnt = wnt_img.img_data[np.newaxis, :, :, :]

        img = np.concatenate((spr, smr, fal, wnt), axis=0)

        assert (np.isnan(img)).any() is not True, 'NaN in Data!'
        img = img.transpose(0, 3, 1, 2)
        img = img.reshape(img.shape[0] * img.shape[1],  img.shape[2], img.shape[3])
        img = torch.tensor(img.copy(), dtype=torch.float)

        return img, patch_index

    def __len__(self):
        return len(self.img_patches)

    def collate_fn(self, batch):
        img_list, index_list = [], []
        for img, patch_index in batch:
            img_list.append(img)
            index_list.append(patch_index)
        return img_list, index_list


class UnetDataloader_for_generalize(data.Dataset):
    def __init__(self, img_patches, lab_patches, spr_patches, smr_patches, fal_patches, wnt_patches, indices, filename_,
                 augmentations=False, patch_size=64):  # data loader #params nrange
        super(UnetDataloader_for_generalize, self).__init__()
        self.filename_ = filename_
        self.indices = indices
        self.img_patches = img_patches
        self.lab_patches = lab_patches
        self.spr_patches = spr_patches
        self.smr_patches = smr_patches
        self.fal_patches = fal_patches
        self.wnt_patches = wnt_patches
        self.augmentations = augmentations
        self.patch_size = patch_size

    def __getitem__(self, index):

        image_id = [float(self.filename_.split("_")[0]),
                    float(self.filename_.split("_")[1]),
                    int(self.indices[index][0]),
                    int(self.indices[index][2]),
                    ]

        patch_index = self.indices[index]
        lab_img = Labels(lab_data=self.lab_patches[index])
        lab = lab_img.img_data


        spr_img = Images(img_data=self.spr_patches[index])
        spr_img.normalize(method='mean_std')
        spr_img.img_data = add_position_info(spr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        spr_img.add_season_info(season='spring')
        spr = spr_img.img_data[np.newaxis, :, :, :]

        smr_img = Images(img_data=self.smr_patches[index])
        smr_img.normalize(method='mean_std')
        smr_img.img_data = add_position_info(smr_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        smr_img.add_season_info(season='summer')
        smr = smr_img.img_data[np.newaxis, :, :, :]

        fal_img = Images(img_data=self.fal_patches[index])
        fal_img.normalize(method='mean_std')
        fal_img.img_data = add_position_info(fal_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        fal_img.add_season_info(season='autumn')
        fal = fal_img.img_data[np.newaxis, :, :, :]

        wnt_img = Images(img_data=self.wnt_patches[index])
        wnt_img.normalize(method='mean_std')
        wnt_img.img_data = add_position_info(wnt_img.img_data, lon=image_id[0], lat=image_id[1], patch_size=self.patch_size)
        wnt_img.add_season_info(season='winter')
        wnt = wnt_img.img_data[np.newaxis, :, :, :]

        img = np.concatenate((spr, smr, fal, wnt), axis=0)

        assert (np.isnan(img)).any() is not True, 'NaN in Data!'
        img = img.transpose(0, 3, 1, 2)
        img = img.reshape(img.shape[0] * img.shape[1],  img.shape[2], img.shape[3])
        img = torch.tensor(img.copy(), dtype=torch.float)
        label_data = np.expand_dims(lab, axis=0).astype(np.float)
        label = torch.tensor(label_data.copy(), dtype=torch.float, requires_grad=True)
        return img, label

    def __len__(self):
        return len(self.img_patches)

    def collate_fn(self, batch):
        img_list, lab_list = [], []
        for img, lab in batch:
            img_list.append(img)
            lab_list.append(lab)
        return img_list, lab_list
