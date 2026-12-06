#!/usr/bin/env python3
"""Prepare four portable annotation packages from the existing pose dataset."""
import argparse
import base64
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RYAN = HERE.parents[1]
SOURCE = RYAN / 'Phase_single_digit_BB/Training_dataset/YOLO_Pose_detection_training_set_manual_label'


def data_url(image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('PNG encoding failed')
    return 'data:image/png;base64,' + base64.b64encode(encoded).decode('ascii')


def rectify(image, points):
    # The existing Stage I OpenCV perspective method, using the manually defined
    # TL/BL/BR/TR order. Do not rotate the long axis of a vertical digit slot.
    tl, bl, br, tr = np.asarray(points, dtype=np.float32)
    width = max(1, round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))))
    height = max(1, round(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr))))
    destination = np.asarray([[0, 0], [0, height-1], [width-1, height-1], [width-1, 0]], dtype=np.float32)
    if width < 2 or height < 2:
        raise ValueError('Digit quadrilateral is too small')
    matrix = cv2.getPerspectiveTransform(np.asarray([tl,bl,br,tr]), destination)
    return cv2.warpPerspective(image, matrix, (width,height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=HERE/'packages')
    parser.add_argument('--seed', type=int, default=539)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output exists; choose a new --output directory.')
    manifest = json.loads((args.source/'split_manifest.json').read_text())
    items = [(split, row) for split, rows in manifest['splits'].items() for row in rows]
    ids = [row['image_id'] for _, row in items]
    if len(set(ids)) != len(ids) or len(items) < 500:
        raise ValueError('Source IDs are duplicated or fewer than 500.')
    rng = random.Random(args.seed)
    selected = rng.sample(sorted(items, key=lambda item:item[1]['image_id']), 500)
    rng.shuffle(selected)
    template = (HERE/'index.html').read_text()
    args.output.mkdir(parents=True)
    assignment = []
    for group in range(4):
        images = []
        for split, row in selected[group*125:(group+1)*125]:
            image_id = row['image_id']
            image = cv2.imread(str(args.source/'images'/split/(image_id+'.png')))
            if image is None:
                raise ValueError(f'Cannot read image {image_id}')
            height, width = image.shape[:2]
            lines = (args.source/'labels'/split/(image_id+'.txt')).read_text().splitlines()
            if len(lines) != row['digit_count']:
                raise ValueError(f'Wrong slot count for {image_id}')
            slots = []
            for line in lines:
                values = line.split()
                if len(values) != 13 or values[0] != '0':
                    raise ValueError(f'Invalid pose label for {image_id}')
                points = [[float(values[i])*width, float(values[i+1])*height] for i in (5,7,9,11)]
                slots.append({'points':points, 'crop':data_url(rectify(image, points))})
            slots.sort(key=lambda s: sum(p[0] for p in s['points'])/4)
            for i, slot in enumerate(slots):
                slot['slot_id'] = f'{image_id}_slot_{i+1:02d}'
            images.append({'image_id':image_id,'split':split,'width':width,'height':height,
                           'image':data_url(image),'slots':slots})
            assignment.append({'image_id':image_id,'split':split,'annotator':group+1,
                               'slots':[s['slot_id'] for s in slots]})
        payload = {'schema':'digit-recognition-package-v1','package_id':f'seed{args.seed}-annotator{group+1}', 'images':images}
        encoded = json.dumps(payload,separators=(',',':')).replace('</','<\\/')
        page = template.replace('__PACKAGE__',encoded)
        (args.output/f'annotator_{group+1}.html').write_text(page)
    (args.output/'assignments.json').write_text(json.dumps({'seed':args.seed,'images':assignment},indent=2)+'\n')
    print('Prepared',len(assignment),'images and',sum(len(r['slots']) for r in assignment),'slots:',dict(Counter(r['split'] for r in assignment)))

if __name__ == '__main__':
    main()
