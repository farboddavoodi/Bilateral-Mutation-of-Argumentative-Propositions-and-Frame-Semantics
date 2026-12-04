"""Repository-local readers for the published PerSRL reconstruction."""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'datasets' / 'PerSRL' / 'PerSRL_status30.zip'
ZIP_SHA = 'f0c31d61c6d9e19fbca857a610cd6a93f5c1b3c34ea6aa29cb3376edc8323479'
JSONL_SHA = '12bb7947dc4bb69fdc6ee2be13133b5156aacab1a40bfbda39ec177dabbe7caf'
EXPECTED_ROWS = 32729


def load_persrl(*, csv_compatible=False, archive=None):
    """Return the three columns expected by the legacy Persian notebooks.

    Unknown PropBank codes are explicitly opaque; no historical BIO labels
    or experimental split membership are fabricated. An optional verified
    complete codebook can be provided through SRL_PROP_BANK_CODEBOOK.
    """
    import pandas as pd

    path = Path(archive or os.getenv('SRL_PERSRL_ARCHIVE', str(ARCHIVE)))
    archive_digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            archive_digest.update(chunk)
    if archive_digest.hexdigest() != ZIP_SHA:
        raise ValueError(f'Unexpected PerSRL v1 archive checksum: {path}')
    mapping = {'5': 'O', '10': 'B-A0', '35': 'B-A2', '95': 'B-NVE',
               '135': 'B-V', '140': 'B-PRP', '55': 'B-TMP', '15': 'B-N-V',
               '30': 'B-A1', '190': 'B-Arg2_B1'}
    supplied = os.getenv('SRL_PROP_BANK_CODEBOOK')
    if supplied:
        mapping = json.loads(Path(supplied).read_text(encoding='utf-8'))
        if not isinstance(mapping, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
            raise ValueError('Codebook must be a JSON object mapping strings to strings.')
        if mapping.get('5') != 'O':
            raise ValueError('Code 5 must map to the outside label O.')
    rows = []
    codes_seen = set()
    digest = hashlib.sha256()
    with ZipFile(path) as z, z.open('PerSRL_status30.jsonl') as f:
        for line in f:
            digest.update(line)
            row = json.loads(line)
            codes = row['propBankCodes']
            labels = row['frameNetTags']
            if not len(row['tokens']) == len(codes) == len(labels):
                raise ValueError(f'Unaligned data record {row["id"]}')
            codes_seen.update(codes)
            prop = [mapping.get(code, f'PB_CODE_{code}') for code in codes]
            rows.append({'words': row['words'],
                         'frameNetTags': repr(labels) if csv_compatible else labels,
                         'propBankTags': repr(prop) if csv_compatible else prop})
    if digest.hexdigest() != JSONL_SHA or len(rows) != EXPECTED_ROWS:
        raise ValueError('PerSRL v1 data integrity check failed.')
    unknown = codes_seen - set(mapping)
    if unknown:
        warnings.warn(f'PerSRL reconstruction: {len(unknown)} PropBank codes are opaque '
                      'PB_CODE_* labels. Runs are not exact replications of historical BIO-label experiments.',
                      UserWarning, stacklevel=2)
    return pd.DataFrame(rows, columns=['words', 'frameNetTags', 'propBankTags'])


def require_english_inputs():
    """Locate the original English inputs without assuming a private Drive."""
    base = Path(os.getenv('SRL_ENGLISH_DATA_DIR', str(ROOT / 'datasets' / 'EnSRL')))
    predictions = base / 'sentences'
    framenet = base / 'framenetdata-1.7' / 'fndata-1.7' / 'lu'
    if not predictions.is_dir() or not any(predictions.rglob('*.json')) or not framenet.is_dir() or not any(framenet.rglob('*.xml')):
        raise RuntimeError('The exact EnSRL inputs are not included in this repository. '
                           'Set SRL_ENGLISH_DATA_DIR to the directory containing sentences/ '
                           '(original prediction JSON files) and framenetdata-1.7/fndata-1.7/lu/ '
                           '(licensed FrameNet XML files). See REPRODUCIBILITY.md.')
    return predictions, framenet

