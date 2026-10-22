"""Run both examples and compare with the v0.2.0 reference rasters."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from compare_to_expected import compare

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['cupy', 'numpy'], default='cupy')
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / 'demo_data/sample_metadata.json').read_text(encoding='utf-8'))
    for sample in metadata['samples']:
        output = root / 'outputs' / sample['expected_output'].replace('_expected', '')
        subprocess.run([sys.executable, str(root / 'run_demo.py'),
            '--input', str(root / 'demo_data' / sample['input']), '--output', str(output),
            '--datetime', sample['recommended_datetime'],
            '--tz-offset', str(sample['recommended_tz_offset']),
            '--deduction', '1.0', '--backend', a.backend], check=True, cwd=root)
        compare(output, root / 'demo_data' / sample['expected_output'])
    print(f'PASS: both SHADE 0.2.0 examples match; backend={a.backend}, deduction=1.0.')

if __name__ == '__main__': main()
