from national_final import *
import os,sys
import shutil
sys.path.insert(0,str(BASE.parent))
import figure1_release,figure2_revised

def main():
    root=OUT/'figures/project'
    root.mkdir(exist_ok=True,parents=True)
    inputs=OUT/'qa'
    alias=inputs/'national_corrected_source.npz'
    try:os.link(inputs/'final_cells.npz',alias)
    except FileExistsError:assert os.path.samefile(inputs/'final_cells.npz',alias)
    number=int(sys.argv[1])
    mod=figure1_release if number==1 else figure2_revised
    mod.PUB=root;mod.SRC=inputs
    mod.main('direct')
    folder=root/f'Figure{number}'/'source_data'
    if number==1:folder=folder/'national'
    target=SC/f'Fig{number}';target.mkdir(exist_ok=True)
    for p in folder.glob('*.csv'):shutil.copyfile(p,target/p.name)
if __name__=='__main__':main()
