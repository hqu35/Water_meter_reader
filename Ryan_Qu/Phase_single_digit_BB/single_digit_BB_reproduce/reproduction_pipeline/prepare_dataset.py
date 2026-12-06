#!/usr/bin/env python3
"""Unpack the supplied datasets and build an experiment in local scratch."""
from pathlib import Path
from zipfile import ZipFile
import argparse, json, math, shutil

parser = argparse.ArgumentParser()
parser.add_argument('--experiment', choices=['E1','E2','E3','E4'], required=True)
parser.add_argument('--archives', type=Path, required=True, help='Folder containing real.zip, diffusion.zip and graphics.zip')
parser.add_argument('--output', type=Path, required=True, help='New output directory; must not already exist')
args = parser.parse_args()
experiment = args.experiment
root = args.output.resolve()
root.mkdir(parents=True, exist_ok=False)
(root / 'results').mkdir()
source = root / 'source'; data = root / 'dataset'
for archive in ('real.zip', 'diffusion.zip', 'graphics.zip'):
    with ZipFile(args.archives / archive) as z:
        z.extractall(source)
real = source / 'YOLO_Pose_detection_training_set_manual_label'
diff = source / 'diffusion_pose_dataset'
graphics = source / 'graphics_pose_dataset'
for split in ('train', 'val', 'test'):
    for kind in ('images', 'labels'):
        (data / kind / split).mkdir(parents=True, exist_ok=True)
counts = {}
def copy_pose(src, split, prefix):
    images = sorted((src / 'images' / split).glob('*.png'))
    labels = src / 'labels' / split
    assert {p.stem for p in images} == {p.stem for p in labels.glob('*.txt')}
    for image in images:
        label = labels / (image.stem + '.txt')
        lines = label.read_text().splitlines(); assert lines
        for line in lines:
            a = line.split(); assert len(a) == 13 and a[0] == '0'
            assert all(math.isfinite(float(x)) and 0 <= float(x) <= 1 for x in a[1:])
        shutil.copy2(image, data / 'images' / split / (prefix + image.name))
        shutil.copy2(label, data / 'labels' / split / (prefix + label.name))
    return len(images)
for split, expected in [('val',40), ('test',100)]:
    counts['real_' + split] = copy_pose(real, split, 'real_'); assert counts['real_' + split] == expected
if experiment != 'E4':
    counts['real_train'] = copy_pose(real, 'train', 'real_'); assert counts['real_train'] == 524
if experiment != 'E2':
    counts['diffusion_train'] = copy_pose(diff, 'train', 'diff_'); assert counts['diffusion_train'] == 2177
if experiment != 'E1':
    counts['graphics_train'] = copy_pose(graphics, 'train', 'graphics_'); assert counts['graphics_train'] == 300
(data / 'dataset.yaml').write_text(f'path: {data}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: digit_slot\nkpt_shape: [4, 2]\n')
(root / 'results' / 'dataset_counts.json').write_text(json.dumps(counts, indent=2)+'\n')
print('DATASET_COUNTS', counts, flush=True)
shutil.rmtree(source)
