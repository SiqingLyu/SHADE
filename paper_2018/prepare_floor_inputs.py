"""Recover the exact storey values used by building/run_buildings.sh from published metre tiles."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import rasterio
from rasterio.io import MemoryFile

def recover(archive, table, destination, working_inventory):
    original = Path(__file__).resolve().parent / 'building/inventory.json'
    if working_inventory.resolve() == original:
        raise ValueError('Supply inventory.json in a separate working copy of building/.')
    contract = json.loads(original.read_text())
    with table.open(newline='') as f:
        rows = list(csv.DictReader(f))
    destination.mkdir(exist_ok=True, parents=True)
    if any(destination.iterdir()):
        raise ValueError('Choose an empty floor directory.')
    hashes = {}
    with ZipFile(archive) as z:
        assert len(rows) == len(set(x['tile'] for x in rows)) == len(z.namelist()) == 3411
        for row in rows:
            name = row['tile']
            assert Path(name).name == name
            raw = z.read(name)
            assert hashlib.sha256(raw).hexdigest() == row['output_sha256']
            floor = name.replace('building_height_m_', 'CBRA_NoS_')
            assert contract['files'][floor] == row['input_floor_sha256']
            with MemoryFile(raw) as mem, mem.open() as ds:
                a = ds.read(1)
                assert a.dtype == np.uint8 and ds.nodata == 0 and not (a % 3).any()
                with rasterio.open(destination/floor,'w',**ds.profile) as out:
                    out.write(a//3,1)
            with rasterio.open(destination/floor) as out:
                np.testing.assert_array_equal(out.read(1)*3,a)
            with (destination/floor).open('rb') as f:
                h=hashlib.sha256()
                for block in iter(lambda:f.read(1<<20),b''): h.update(block)
                hashes[floor]=h.hexdigest()
    assert set(hashes) == set(contract['files'])
    contract['files'] = hashes
    working_inventory.write_text(json.dumps(contract),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('archive','table','destination','working_inventory'):
        parser.add_argument(arg,type=Path)
    recover(**vars(parser.parse_args()))
