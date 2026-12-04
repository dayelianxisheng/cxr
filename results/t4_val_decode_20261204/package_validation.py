import csv
import hashlib
import json
import tarfile
from pathlib import Path

dataset = Path('E:/data/datasets/cxr_methods_20261203')
output = Path('E:/data/cxr_val_decode_20261204')
output.mkdir(exist_ok=True)
manifest = dataset / 'valid_manifest.csv'
with manifest.open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 2568
assert len({r['Study_id'] for r in rows}) == 1559
paths = [Path(r['image_path']).resolve(strict=True) for r in rows]
relative = [path.relative_to(dataset).as_posix() for path in paths]
assert len(set(relative)) == len(rows)
assert all(path.is_file() for path in paths)
archive = output / 'validation_originals.tar'
staging = archive.with_suffix('.partial')
print('VALIDATION', len(rows), 'images,', sum(path.stat().st_size for path in paths), 'bytes', flush=True)
with tarfile.open(staging, 'w') as tar:
    tar.add(manifest, arcname='valid_manifest.csv')
    for index, (path, member) in enumerate(zip(paths, relative, strict=True), 1):
        tar.add(path, arcname=member, recursive=False)
        if index % 512 == 0:
            print('PACK', index, '/', len(rows), flush=True)
staging.replace(archive)
with archive.open('rb') as f:
    sha = hashlib.file_digest(f, 'sha256').hexdigest()
(output / 'validation_originals.sha256').write_text(f'{sha}  {archive.name}\n', encoding='ascii')
print('COMPLETE', archive.stat().st_size, sha, flush=True)
