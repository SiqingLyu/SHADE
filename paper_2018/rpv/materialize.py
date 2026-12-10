"""Expand portable path tokens in the archived calculation scripts into a new directory."""
import argparse
import json
from pathlib import Path
import re

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('target',type=Path)
    args=p.parse_args()
    target=args.target.resolve()
    if target.exists() and any(target.iterdir()):
        p.error('Use an empty destination')
    roots=json.loads(args.config.read_text(encoding='utf8'))
    roots['PROJECT']=target.as_posix()
    # Datasets retain their configured mount. Three external code paths redirect to bundled snapshots.
    external=Path(__file__).resolve().parent/'drive_d_scripts'
    overrides={'__ROOT_DRIVE_D__/'+f.relative_to(external).as_posix():target/'drive_d_scripts'/f.relative_to(external) for f in external.rglob('*.py')}
    def replace(match):
        key=match.group(1)
        if not roots.get(key) or roots[key].startswith('<'):
            raise ValueError('Set path for '+key+' in config')
        return Path(roots[key]).as_posix().rstrip('/')
    templates=Path(__file__).resolve().parent/'templates'
    sources=[(f,target/f.relative_to(templates)) for f in templates.rglob('*')]
    sources.extend((f,target/'drive_d_scripts'/f.relative_to(external)) for f in external.rglob('*.py'))
    for src,dst in sources:
        if not src.is_file() or '__pycache__' in src.parts: continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        if src.suffix in {'.csv','.geojson'}:
            dst.write_bytes(src.read_bytes())
            continue
        value=src.read_text(encoding='utf-8-sig')
        for k,f in overrides.items():
            value=value.replace(k,f.as_posix()).replace(k.replace('/',chr(92)),f.as_posix())
        value=re.sub(r'__ROOT_([A-Z_]+)__',replace,value)
        dst.write_text(value,encoding='utf8')
    print('Expanded calculation sources into',target)

if __name__=='__main__':
    main()
