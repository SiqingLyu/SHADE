import os
import rasterio
import numpy as np


def main(overall_pv, sf_file, save_file):
    with rasterio.open(overall_pv) as sh, rasterio.open(sf_file) as sf:
        sh_data = sh.read(1).astype(float)
        sf_data = sf.read(1).astype(float)
        sf_data[sf_data == -9999] = 1.0
        pv_sf = sh_data * sf_data
        # pv_sf[pv_sf<0] = -9999
        profile = sh.profile.copy()

        with rasterio.open(save_file, "w", **profile) as dst:
            dst.write(pv_sf, 1)


def diff_data(ours, others, save_file, area_file):
    with rasterio.open(ours) as our, rasterio.open(others) as other, rasterio.open(area_file) as area:
        our_data = our.read(1)
        other_data = other.read(1)
        # area_data = area.read(1)

        # mask = (our_data >= 0) & (other_data >= 0)
        # print(np.sum(area_data[area_data>0]))

        # area_data[~mask] = 0
        # print(np.sum(area_data[area_data>0]))

        # our_data = np.where(mask, our_data, 0.0)
        # other_data = np.where(mask, other_data, 0.0)
        # # print(len(our_data[mask]))
        # # print(len(our_data[our_data>0]))
        # # print(len(other_data[other_data>0]))
        profile = our.profile.copy()
        #
        diff =our_data - other_data
        # # diff = our_data - other_data
        #
        diff_ratio = np.where(our_data>0, diff/our_data, 0)
        print(np.sum(diff))
        # print(np.sum(our_data))
        # print(np.sum(diff) / np.sum(our_data))
        # diff_1 = np.where(diff_ratio < 0, diff_ratio, 0)
        # diff_2 = np.where(diff_ratio > 0, diff_ratio, 0)
        # extreme_area = np.where((diff_ratio > 0.2) & (diff_ratio < 1), 1, 0)
        with rasterio.open(save_file, "w", **profile) as dst:
            dst.write(diff, 1)


if __name__ == '__main__':
    # main(overall_pv=r"2.Statistic\Capacity\PV_from_CF_1km_100deployable_to_rebuild_shi\annual\pv_gen_theory_2018.tif",
    #      sf_file=r"3.Analysis\Comparison\Ours\National_1km_SF.tif",
    #      save_file=r"3.Analysis\PV_Potential\Physical\Ours.tif")
    # main(overall_pv=r"2.Statistic\Capacity\PV_PHYSICAL_from_Radiation_1km_bboxRoofTotal\annual\physical_rad_theory_2018.tif",
    #      sf_file=r"3.Analysis\Comparison\Shi et.al.,2025\RebuildResults\BF_blockscale_1km.tif",
    #      save_file=r"3.Analysis\PV_Potential\Physical\Shi.tif")

    diff_data(ours=os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/Ours.tif'),
              others=os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/Shi.tif'),
              save_file=os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/diff.tif'),
              area_file=os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults/roof_area_1km_from_cbra.tif'))