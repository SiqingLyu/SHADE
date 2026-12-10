'''
custom definition
'''
import random
import numpy as np
from skimage.transform import rotate
from skimage.exposure import rescale_intensity


# from scipy.misc import imrotate
# import cv2
def my_segmentation_transforms_multi(images, segmentation):
    # rotate
    if random.random() > 0.5:
        angle = (np.random.randint(11) + 1) * 15
        # angles=[30, 60, 120, 150, 45, 135] old ones
        # angle = random.choice(angles)
        for ii in range(len(images)):
            images[ii] = rotate(images[ii], angle)  # 1: Bi-linear (default)
        segmentation = rotate(segmentation, angle, order=0)  # Nearest-neighbor
        # segmentation = imrotate(segmentation, angle, interp='nearest') # old ones

    # flip left-right
    if random.random() > 0.5:
        for ii in range(len(images)):
            images[ii] = np.fliplr(images[ii])
        segmentation = np.fliplr(segmentation)

    # flip up-down
    if random.random() > 0.5:
        for ii in range(len(images)):
            images[ii] = np.flipud(images[ii])
        segmentation = np.flipud(segmentation)

    # brightness
    ratio = random.random()
    if ratio > 0.5:
        for ii in range(len(images)):
            images[ii] = rescale_intensity(images[ii], out_range=(0, ratio))  # (0.5, 1)

    return images, segmentation

def my_segmentation_transforms(image, segmentation):
    # rotate
    if random.random() > 0.5:
        angle = (np.random.randint(11) + 1) * 15
        # angles=[30, 60, 120, 150, 45, 135] old ones
        # angle = random.choice(angles)
        image = rotate(image, angle) # 1: Bi-linear (default)
        segmentation = rotate(segmentation, angle, order=0) # Nearest-neighbor
        # segmentation = imrotate(segmentation, angle, interp='nearest') # old ones

    #flip left-right
    if random.random() > 0.5:
        image = np.fliplr(image)
        segmentation = np.fliplr(segmentation)

    #flip up-down
    if random.random() > 0.5:
        image = np.flipud(image)
        segmentation = np.flipud(segmentation)

    # brightness
    ratio=random.random()
    if  ratio>0.5:
        image = rescale_intensity(image, out_range=(0, ratio)) #(0.5, 1)

    return image, segmentation

# def my_segmentation_transforms(image_A, image_B, segmentation, lab, sth, NoS):
#     # rotate
#     if random.random() > 0.5:
#         angle = (np.random.randint(11) + 1) * 15
#         # angles=[30, 60, 120, 150, 45, 135] old ones
#         # angle = random.choice(angles)
#         image_B = rotate(image_B, angle)  # 1: Bi-linear (default)
#         image_A = rotate(image_A, angle)  # 1: Bi-linear (default)
#         segmentation = rotate(segmentation, angle, order=0)  # Nearest-neighbor
#         lab = rotate(lab, angle, order=0)  # Nearest-neighbor
#         sth = rotate(sth, angle, order=0)  # Nearest-neighbor
#         NoS = rotate(NoS, angle, order=0)  # Nearest-neighbor
#         # segmentation = imrotate(segmentation, angle, interp='nearest') # old ones
#
#     # flip left-right
#     if random.random() > 0.5:
#         image_A = np.fliplr(image_A)
#         image_B = np.fliplr(image_B)
#         segmentation = np.fliplr(segmentation)
#         lab = np.fliplr(lab)
#         sth = np.fliplr(sth)
#         NoS = np.fliplr(NoS)
#
#     # flip up-down
#     if random.random() > 0.5:
#         image_A = np.flipud(image_A)
#         image_B = np.flipud(image_B)
#         segmentation = np.flipud(segmentation)
#         lab = np.flipud(lab)
#         sth = np.flipud(sth)
#         NoS = np.flipud(NoS)
#
#     # brightness
#     ratio = random.random()
#     if ratio > 0.5:
#         image_A = rescale_intensity(image_A, out_range=(0, ratio))  # (0.5, 1)
#         image_B = rescale_intensity(image_B, out_range=(0, ratio))  # (0.5, 1)
#
#     return image_A, image_B, segmentation, lab, sth, NoS


def my_segmentation_transforms_group(image_list, label_list, random_num=1, angle_int=5):
    # # rotate
    # if random_num > 0.5:
    #     angle = (angle_int + 1) * 15
    #     # angles=[30, 60, 120, 150, 45, 135] old ones
    #     # angle = random.choice(angles)
    #     for ii in range(len(image_list)):
    #         image_list[ii] = rotate(image_list[ii], angle)
    #     for ii in range(len(label_list)):
    #         label_list[ii] = rotate(label_list[ii], angle, order=0)

    # flip left-right
    if random_num > 0.5:
        for ii in range(len(image_list)):
            image_list[ii] = np.fliplr(image_list[ii])
        for ii in range(len(label_list)):
            label_list[ii] = np.fliplr(label_list[ii])

    # # flip up-down
    # if random_num > 0.5:
    #     for ii in range(len(image_list)):
    #         image_list[ii] = np.flipud(image_list[ii])
    #     for ii in range(len(label_list)):
    #         label_list[ii] = np.flipud(label_list[ii])

    # brightness

    if random_num > 0.5:
        for ii in range(len(image_list)):
            image_list[ii] = rescale_intensity(image_list[ii], out_range=(0, random_num))

    return image_list, label_list


def my_segmentation_transforms_crop(image, segmentation, th):
    # random crop
    h = image.shape[0]
    offset = h - th
    x1 = random.randint(0, offset)
    y1 = random.randint(0, offset)
    image = image[x1:x1 + th, y1:y1 + th, :]
    segmentation = segmentation[x1:x1 + th, y1:y1 + th]

    # rotate
    if random.random() > 0.5:
        angles = [30, 60, 120, 150, 45, 135]
        angle = random.choice(angles)
        image = rotate(image, angle)
        segmentation = rotate(segmentation, angle, order=0)  # Nearest-neighbor
        # segmentation = imrotate(segmentation, angle, interp='nearest') # old ones

    # flip left-right
    if random.random() > 0.5:
        image = np.fliplr(image)
        segmentation = np.fliplr(segmentation)

    # flip up-down
    if random.random() > 0.5:
        image = np.flipud(image)
        segmentation = np.flipud(segmentation)

    return image, segmentation
