"""Small durable I/O and explicit source identities for the new runner."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import uuid

from jeet_portable.common import (assert_no_reparse, atomic_bytes, atomic_json,
    fingerprint, gpu_lease, load_json, log, owned_environment, retry_io,
    safe_relative, sha256_file, stamp, utc_now, workspace_lock)

from . import VERSION

MODULE_DIR = Path(__file__).resolve().parent
MODELS = ('dlinear','nlinear','tide','tsmixer','itransformer','patchtst','nbeats','nhits')
SEEDS = (42,123,777)
OUTPUTS = ('global','scratch','full_ft_raw','full_ft_fixed','full_ft_hierarchical',
           'l2sp_raw','l2sp_fixed','l2sp_hierarchical')
METHODS = ('global','scratch','full_ft','l2sp')
HOUR_NS = 3_600_000_000_000


class ForecastError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ForecastError(message)


def json_ready(value):
    """No nonstandard NaN in audit JSON; retain unavailable numeric values as null."""
    import math
    if isinstance(value, dict):
        return {str(k):json_ready(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return json_ready(value.tolist())
    if hasattr(value, 'item'):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dump_json(path, value):
    atomic_json(Path(path), json_ready(value))


def write_csv(path, records, fields=None):
    records = list(records)
    if fields is None:
        fields = list(dict.fromkeys(k for row in records for k in row)) or ['status']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='raise')
    writer.writeheader()
    for row in records:
        clean={}
        for k,v in row.items():
            v=json_ready(v)
            clean[k]=json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(dict,list)) else v
        writer.writerow(clean)
    atomic_bytes(Path(path), stream.getvalue().encode('utf-8-sig'))


def write_npz(path, **arrays):
    import numpy as np
    stream=io.BytesIO()
    np.savez_compressed(stream, **arrays)
    atomic_bytes(Path(path), stream.getvalue())


def read_csv(path):
    def consume():
        with Path(path).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    return retry_io(consume)


def uid_key(value):
    require(re.fullmatch(r'U[0-9]+',str(value)) is not None, 'Invalid customer ID')
    return int(str(value)[1:])


def safe_revision(value):
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}',value)),
            'Revision must contain 1–48 letters, digits, underscores or hyphens.')
    return value


def config_dir(root):
    return Path(root)/'eweld/configs/forecast_k3_8model_v1'


def source_manifest():
    files=[]
    for p in sorted(MODULE_DIR.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix.lower() in {'.py','.json'}:
            files.append({'path':p.relative_to(MODULE_DIR).as_posix(),
                          'sha256':sha256_file(p),'bytes':p.stat().st_size})
    return {'fingerprint':fingerprint(files),'files':files}


def verify_original_sources(root):
    manifest=load_json(config_dir(root)/'ORIGINAL_SOURCE_MANIFEST.json')
    base=MODULE_DIR/'vendor/jeet_original'
    for row in manifest['files']:
        path=safe_relative(base,row['path'])
        require(path.stat().st_size==row['bytes'] and sha256_file(path)==row['sha256'],
                'Original builder/reference source changed: '+row['path'])
    return manifest


def immutable_record(directory, prefix, value):
    """Critical completions get an immutable record even if a mutable status is locked."""
    path=Path(directory)/(prefix+'_'+stamp()+'_'+uuid.uuid4().hex[:8]+'.json')
    dump_json(path,value)
    return path


def file_identity(path):
    path=Path(path)
    return {'sha256':sha256_file(path),'bytes':path.stat().st_size}


def elapsed(start):
    return round(time.monotonic()-start,6)

