#!/usr/bin/env python3
"""Merge team annotation exports and create a split-preserving classifier dataset."""
import argparse
import base64
import json
import re
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports',nargs='+',type=Path,help='Downloaded team annotation JSON files')
    parser.add_argument('--packages',type=Path,default=HERE/'packages')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output exists; choose a new output directory.')
    packages={}
    for page in sorted(args.packages.glob('annotator_*.html')):
        match=re.search(r'<script id="package" type="application/json">(.*?)</script>',page.read_text(),re.S)
        if not match:
            raise ValueError(f'Package data missing from {page}')
        package=json.loads(match.group(1)); packages[package['package_id']]=package
    slots={}
    for package in packages.values():
        for image in package['images']:
            for slot in image['slots']:
                if slot['slot_id'] in slots:
                    raise ValueError('Duplicate slot across packages: '+slot['slot_id'])
                slots[slot['slot_id']] = (package['package_id'],image,slot)
    labels={}
    for path in args.exports:
        payload=json.loads(path.read_text())
        if payload.get('schema')!='watermeter-digit-recognition-v1' or payload.get('package_id') not in packages:
            raise ValueError(f'Unrecognized export: {path}')
        for row in payload['annotations']:
            slot_id=row['slot_id']
            if slot_id not in slots or slot_id in labels:
                raise ValueError(f'Unknown or duplicate slot: {slot_id}')
            package_id,image,slot=slots[slot_id]
            if package_id!=payload['package_id'] or image['image_id']!=row['image_id'] or image['split']!=row['split']:
                raise ValueError(f'Identity or split mismatch: {slot_id}')
            if not (row.get('uncertain') is True and row.get('class_id') is None or row.get('uncertain') is False and type(row.get('class_id')) is int and 0<=row['class_id']<=19):
                raise ValueError(f'Invalid class or uncertainty: {slot_id}')
            labels[slot_id]=row
    args.output.mkdir(parents=True)
    counts=Counter(); by_split=Counter(); uncertain=[]
    # Zero-padded names preserve numeric class order under torchvision ImageFolder.
    for split in ('train', 'val', 'test'):
        for class_id in range(20):
            (args.output/'images'/split/f'{class_id:02d}').mkdir(parents=True,exist_ok=True)
    for slot_id,row in labels.items():
        _,image,slot=slots[slot_id]
        if row['uncertain']:
            uncertain.append(row)
            continue
        folder=args.output/'images'/image['split']/f"{row['class_id']:02d}"
        folder.mkdir(parents=True,exist_ok=True)
        (folder/(slot_id+'.png')).write_bytes(base64.b64decode(slot['crop'].split(',',1)[1]))
        counts[row['class_id']]+=1; by_split[image['split']]+=1
    (args.output/'merged_annotations.json').write_text(json.dumps({'schema':'watermeter-digit-recognition-merged-v1','annotations':list(labels.values())},indent=2)+'\n')
    summary={'total_slots':len(slots),'annotated_slots':len(labels),'unannotated_slots':len(slots)-len(labels),'uncertain_slots':len(uncertain),
             'classification_samples':sum(counts.values()),'samples_by_split':dict(by_split),
             'class_counts':{str(i):counts[i] for i in range(20)},
             'missing_rolling_classes':[i for i in range(10,20) if counts[i]==0],
             'rolling_classes_fewer_than_10':[i for i in range(10,20) if counts[i]<10]}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
