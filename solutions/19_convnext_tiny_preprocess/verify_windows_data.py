"""Validate the exact transferred originals and loader manifests before Windows training."""
import argparse, csv, hashlib, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    expected=json.loads((a.data/'expected.json').read_text())
    expected_paths={str((a.data/r['relative']).resolve()).casefold() for r in expected}
    splits={}
    for name in ['train','valid']:
        rows=list(csv.DictReader((a.data/f'{name}_manifest.csv').open(encoding='utf-8')))
        splits[name]=rows
        for row in rows:
            assert Path(row['image_path']).is_file(),row['image_path']
            assert all(row[f'class_{i}'] in ('0','1') for i in range(10))
        print(f'{name}: images={len(rows)} studies={len({r["Study_id"] for r in rows})}',flush=True)
    for key in ['Study_id','Subject_id','Dicom_id','image_path']:
        assert not ({r[key] for r in splits['train']}&{r[key] for r in splits['valid']}),key
    actual={str(Path(r['image_path']).resolve()).casefold() for rows in splits.values() for r in rows}
    assert actual==expected_paths,'manifest/transfer file set mismatch'
    def check(row):
        path=a.data/row['relative']
        assert path.stat().st_size==row['bytes'],str(path)
        with path.open('rb') as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
        assert h.hexdigest()==row['sha256'],f'hash mismatch: {path}'
        with Image.open(path) as im:im.load()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(check,expected),1):
            if i%2000==0:print(f'verified originals {i}/{len(expected)}',flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    record={'passed':True,'images':len(expected),'data':str(a.data),'manifest_sha256':{n:hashlib.sha256((a.data/n).read_bytes()).hexdigest() for n in ['train_manifest.csv','valid_manifest.csv','expected.json']}}
    a.out.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('WINDOWS_DATA_GATE_PASS',flush=True)

if __name__=='__main__':main()
