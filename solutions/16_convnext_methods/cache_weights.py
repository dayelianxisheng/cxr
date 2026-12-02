"""Download only declared public natural-image upstream weights and record provenance."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

MODELS = {
    'convnext_base.fb_in22k_ft_in1k_384': ('imagenet-22k -> imagenet-1k', 'apache-2.0'),
    'convnext_base.fb_in1k': ('imagenet-1k', 'apache-2.0'),
    'convnextv2_base.fcmae_ft_in22k_in1k_384': ('ImageNet FCMAE and ImageNet fine-tuning', 'cc-by-nc-4.0'),
}
if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    records=[]
    for name,(data,license_) in MODELS.items():
        repo='timm/'+name
        info=HfApi().model_info(repo)
        if info.gated:
            raise ValueError(f'gated weights are not permitted: {repo}')
        card=info.card_data.to_dict() if info.card_data else {}
        if card.get('license') != license_:
            raise ValueError(f'license changed for {repo}: {card.get("license")}')
        print(f'DOWNLOAD {repo} revision={info.sha}',flush=True)
        path=Path(snapshot_download(repo,revision=info.sha,allow_patterns=['model.safetensors','config.json','README.md']))
        # timm resolves refs/main in offline mode, so persist the verified revision.
        refs=path.parent.parent/'refs';refs.mkdir(exist_ok=True)
        (refs/'main').write_text(info.sha)
        files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in path.iterdir() if p.is_file()}
        records.append(dict(model=name,repository=repo,revision=info.sha,license=license_,primary_data=data,files=files,
                            nc_restriction='competition evaluation only; no public weight redistribution' if license_=='cc-by-nc-4.0' else None))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
        print(f'VERIFIED {repo}',flush=True)
