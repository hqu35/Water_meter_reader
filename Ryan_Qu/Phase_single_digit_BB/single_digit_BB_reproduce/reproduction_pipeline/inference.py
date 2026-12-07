#!/usr/bin/env python3
"""Predict four digit-slot keypoints and draw their quadrilateral."""
import argparse, json, sys
from pathlib import Path
import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geometry_filter import CONFIDENCE_THRESHOLD, filter_digit_windows

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', required=True, help='Input image or directory')
p.add_argument('--weights', required=True, help='Path to a trained pose model checkpoint')
p.add_argument('--output', default='runs/inference')
p.add_argument('--device', default='cpu')
p.add_argument('--conf', type=float, default=CONFIDENCE_THRESHOLD,
               help='YOLO confidence threshold; geometry filtering also requires 0.25')
a = p.parse_args()
out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
model = YOLO(a.weights)
for result in model.predict(source=a.source, imgsz=640, conf=a.conf, device=a.device, stream=True):
    image = result.orig_img.copy()
    points = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else []
    scores = result.boxes.conf.cpu().tolist() if result.boxes is not None else []
    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
    proposals = [{'box': box.tolist(), 'quad': quad.tolist(), 'score': score}
                 for box, quad, score in zip(boxes, points, scores)]
    keep, removed = filter_digit_windows(proposals)
    detections = []
    for i in keep:
        quad, score = points[i], scores[i]
        vertices = quad.round().astype('int32')
        cv2.polylines(image, [vertices], True, (0, 0, 255), 2)
        for i, (x, y) in enumerate(vertices):
            cv2.circle(image, (int(x), int(y)), 3, (0, 0, 255), -1)
            cv2.putText(image, str(i+1), (int(x)+3, int(y)-3), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 255), 1)
        detections.append({'confidence': score, 'corners_xy': quad.tolist()})
    name = Path(result.path).stem
    cv2.imwrite(str(out/(name+'.jpg')), image)
    (out/(name+'.json')).write_text(json.dumps({'image':result.path, 'keypoint_order':['TL','BL','BR','TR'], 'detections':detections, 'removed':removed}, indent=2)+'\n')
    print(name, len(detections), 'detections')
