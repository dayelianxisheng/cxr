"""Audit the two official development splits and prepare fresh fixed-stop runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml


FIELDS = ("Study_id","Subject_id","Dicom_id","ViewPosition","source", *(f"class_{i}" for i in range(10)))
COUNTS = {"train": (43445,26513), "valid": (2568,1559)}
UPSTREAM = {
    "convnext_base": "bc0cfafc7d7755e8271f51343c4374725bf6409c0434e64028a863c4aca7d9fe",
    "vit_small": "1f1a23442e40d0d6801daae5fc86b15fc432e9188a06d238090af6586f685599",
}
RECIPES = {
    "pad768": ("pad768.yaml", "convnext_base", 5, 8, 2, 8, 768, "pad-bicubic", "linear", "none"),
    "matched": ("matched_top3.yaml", "convnext_base", 5, 16, 1, 4, 448, "pad-bicubic", "cross_view", "none"),
    "vit448": ("vit_small__pad448_mild_rrc.yaml", "vit_small", 7, 16, 1, 4, 448, "pad-mild-rrc", "linear", "none"),
    "vit768": ("vit_small__pad768_cross__weighted_bce.yaml", "vit_small", 7, 16, 1, 4, 768, "pad-bicubic", "cross_view", "sqrt"),
}

def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def manifest_rows(train, valid, image_root):
    record = {}
    combined = []
    seen = {key:set() for key in ("Study_id","Subject_id","Dicom_id","image_path")}
    fieldnames = None
    for split, path in (("train",train),("valid",valid)):
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            assert reader.fieldnames == fieldnames, (split, reader.fieldnames)
            rows = list(reader)
        assert (len(rows),len({r["Study_id"] for r in rows})) == COUNTS[split]
        assert len({r["Dicom_id"] for r in rows}) == len(rows)
        for field, values in seen.items():
            current = {row[field] for row in rows}
            assert "" not in current and not values & current, (split,field)
            values.update(current)
        for row in rows:
            assert (image_root / row["image_path"]).is_file(), row["image_path"]
            assert all(row[f"class_{i}"] in {"0","1"} for i in range(10))
        content = sorted(tuple(row[field] for field in FIELDS) for row in rows)
        study_labels = {r["Study_id"]:tuple(r[f"class_{i}"] for i in range(10)) for r in rows}
        assert all(tuple(r[f"class_{i}"] for i in range(10)) == study_labels[r["Study_id"]] for r in rows)
        record[split] = {
            "file_sha256":file_hash(path),
            "content_sha256":hashlib.sha256(json.dumps(content,separators=(",",":"),ensure_ascii=False).encode()).hexdigest(),
            "images":len(rows), "studies":len(study_labels), "subjects":len({r["Subject_id"] for r in rows}),
        }
        combined.extend(rows)
    return record, fieldnames, combined

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--valid",type=Path,required=True)
    p.add_argument("--image-root",type=Path,required=True)
    p.add_argument("--reference",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--mode",action="append",choices=RECIPES)
    args=p.parse_args()
    data,fields,merged=manifest_rows(args.train,args.valid,args.image_root)
    if args.reference is None:
        print(json.dumps(data))
        return
    expected=json.loads(args.reference.read_text())
    assert all(data[s]["content_sha256"] == expected[s]["content_sha256"] for s in COUNTS), (data,expected)
    root=args.out
    raw=root/"original_configs"
    temp=root/"trainval.partial"
    with temp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)
    manifest=root/"trainval.csv"
    temp.replace(manifest)
    assert len(merged)==46013 and len({r["Study_id"] for r in merged})==28072
    print("TRAINVAL_AUDIT",len(merged),28072,file_hash(manifest),flush=True)
    weights_verified={}
    for key in args.mode:
        cfg_name,family,epoch,batch,accum,workers,size,resize,head,pos=RECIPES[key]
        doc=yaml.safe_load((raw/cfg_name).read_text())
        model=doc["model"]
        training=doc["training"]
        assert model["image_size"]==training["image_size"]==size
        assert (model["resize_mode"],training["resize_mode"])==(resize,resize)
        assert model.get("head_type","linear")==training.get("head","linear")==head
        assert training["bce_pos_weight"]==pos and training["loss"]=="bce"
        assert training["epochs"]==10 and training["model_ema_decay"]==0.999 and training["seed"]==42
        if key=="matched":
            assert training["ranking_mode"]=="matched_top3" and training["ranking_start_epoch"]==2
            assert training["ap_ranking_weight"]==0.1
        weight=args.weights/f"{family}.safetensors"
        if family not in weights_verified:
            weights_verified[family]=file_hash(weight)
            assert weights_verified[family]==UPSTREAM[family], (family,weights_verified[family])
        model.update(pretrained_file=str(weight), batch_size=batch)
        training.update(fixed_stop_epoch=epoch,early_stopping_patience=0,
                        batch_size=batch,valid_batch_size=batch,accumulation_steps=accum,
                        workers=workers,log_every=20)
        (root/cfg_name).write_text(yaml.safe_dump(doc,sort_keys=False),encoding="utf-8")
        print("FIXED_CONFIG",key,model["model_name"],"stop",epoch,"schedule",10,
              "batch",batch,"accum",accum,"upstream",weights_verified[family],flush=True)
    (root/"data_audit.json").write_text(json.dumps({"splits":data,"trainval_sha256":file_hash(manifest),
                                                   "weights_sha256":weights_verified},indent=2)+"\n")

if __name__=="__main__":
    main()
