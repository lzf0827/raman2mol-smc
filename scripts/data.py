from pathlib import Path
import json, hashlib
from functools import cache

from release_io import OUTPUT as PAPER, DATA as ROOT, read_input
PROTECTED = ('gate0', 'b1_step1', 'b1_phase2a', 'b1_phase2b', 'b1_phase2c')
S1, A, B, C = [f'{stage}/metrics_{stage.removeprefix("b1_") if "phase" in stage else stage}.json'
               for stage in PROTECTED[1:]]

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def snapshot():
    return {path.relative_to(ROOT).as_posix(): sha(path)
            for directory in PROTECTED for path in sorted((ROOT / directory).rglob('*'))
            if path.is_file()}

@cache
def read(source):
    return read_input(source)

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')

if __name__ == '__main__':
    write_json(PAPER / 'protected_before.json', snapshot())


SCORES = 'b1_step1/scores_full_sdbs_pubchem50.csv'
INDEP = 'b1_phase2a/scores_unimodal_sdbs.csv'
PANEL = 'b1_step1/panel_full_sdbs_pubchem50.json'
FROZEN = 'b1_phase2c/frozen_inputs_before.json'
VIEWS = ('full', 'clean_distractor')
AVGS = ('Micro', 'Formula-Macro')
R, I, J = 'Raman-only', 'IR-only', 'Joint MMM'
TRI, NORM, IT, INORM = ('TriLogitSum', 'TriLogitSum-Norm', 'Indep-TriLogitSum', 'Indep-TriLogitSum-Norm')
TRIS = (TRI, NORM, IT, INORM)
LOG, GUARD = 'LogitSum', 'Unanimous-Guard Joint'
API, ETH = 'API × NIST', 'ETH-14'
DUAL = 'Dual-2D-Gate (OOF)'
PIS = ('0.0', '0.2', '0.35', '0.5')

def panel(source, view='full'):
    return read(source)['panels'][view]

def val(item, avg='Micro'):
    return item[avg]['estimate']

def interval(item, avg='Micro'):
    return item[avg]['ci95']

def paired(row, reference=J):
    item = row.get('paired', {}).get(reference)
    return item.get('delta', item)['top1'] if item else None

def external_catalog_key(row):
    return row['source'], row['inchi_key_connectivity'], row.get('number')

def external_rows(domain):
    ext = read(C)
    names = {external_catalog_key(row): row for row in ext['catalog']}
    return [(row, names[external_catalog_key(row)])
            for row in ext['query_details'] if row['source'] == domain and row['primary']]
