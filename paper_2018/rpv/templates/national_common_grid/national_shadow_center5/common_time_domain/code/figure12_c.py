from physical import OUT,PRE
import sys,shutil
from pathlib import Path
import numpy as np
sys.path.insert(0,str(PRE/'code'))
import national_final as nf
sys.path.insert(0,str(nf.BASE.parent))
import figure1_release,figure2_revised
def main():
    # These two figures depend only on physical theory, static and dynamic energy.
    inputs=OUT/'qa/figure12_inputs';inputs.mkdir(exist_ok=True)
    with np.load(PRE/'qa/final_cells.npz') as old,np.load(OUT/'qa/physical_c.npz') as gate:
        z={k:old[k] for k in ['row','col','roof','lat','lon','gub','density','admin','physical','area','group','relief']}
        z.update(theory=gate['qualified'],static_physical=gate['static'],dr_physical=100*(gate['static']/z['physical']-1))
        np.savez(inputs/'national_corrected_source.npz',**z)
    for k,mod in enumerate((figure1_release,figure2_revised),1):
        mod.PUB=OUT/'figures/project';mod.SRC=inputs;mod.main('direct')
        folder=mod.PUB/f'Figure{k}'/'source_data'
        if k==1:folder=folder/'national'
        dest=OUT/'source_data'/f'Fig{k}';dest.mkdir(exist_ok=True)
        for f in folder.glob('*.csv'):shutil.copyfile(f,dest/f.name)
    from job import save
    save(OUT/'qa/figure12_layers_ready.json',dict(figures=[1,2],domain_cells=len(z['roof'])))
if __name__=='__main__':main()

