"""Summarize only official-validation training logs; no prediction fitting."""
import argparse
import csv
import json
from pathlib import Path

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args()
    rows=[]
    for path in sorted((args.root/'train/19_convnext_tiny_preprocess').glob('*/*/metrics.csv')):
        entries=list(csv.DictReader(path.open()))
        if not entries: continue
        best=max(entries,key=lambda r:float(r['official_primary']))
        selected_initial = None
        row=dict(experiment=path.parent.name,status='completed' if (path.parent/'completed.json').exists() else 'running',**best)
        initial=path.parent/'initial_metrics.json'
        if initial.exists():
            init=json.loads(initial.read_text())
            row['initial_primary']=init['official_primary']
            row['improved_over_initial']=float(best['official_primary']) > init['official_primary']
            if not row['improved_over_initial']:
                selected_initial = init
                row['epoch'] = 0
                for key in ['official_primary','macro_auc','macro_auc_9','macro_average_precision_9','weighted_f1_9']:
                    row[key] = init[key]
        row['selected_best_primary']=json.loads((path.parent/'completed.json').read_text())['best_official_primary'] if (path.parent/'completed.json').exists() else max(float(best['official_primary']),row.get('initial_primary',-1))
        details=path.parent/'class_metrics.jsonl'
        if details.exists():
            records=[json.loads(line) for line in details.read_text().splitlines()]
            selected=selected_initial or next(x for x in records if x['epoch']==int(best['epoch']))
            for name in ['AP_only','single_image','multi_image','has_lateral']:
                row[name+'_primary']=selected.get('subgroups',{}).get(name,{}).get('official_primary')
            for k in range(9):
                row[f'class{k+1}_auc']=selected['class_auc'][k]
                row[f'class{k+1}_ap']=selected['class_average_precision'][k]
        rows.append(row)
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (args.root/'validation_summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print(f'validation_summary rows={len(rows)}',flush=True)
