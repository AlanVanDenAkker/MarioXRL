"""
In this file, the simpel image, as described in the thesis, is being build, based upon templates and correlation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import cv2
import os
import re

width, height = 10, 10
img_w, img_h = 256, 240

category_map = {
    'mario': 1,
    'big_mario': 2,
    'fire_mario': 3,
    'mushroom': 4,
    'question': 5,
    'pipe': 6,
    'schildpad': 7,
    'big_mushroom': 8,
    'fire_flour': 9,
    'shell': 10,
    'coin':  11,
    'star': 12,
    'flag': 13,
    'ground': 14
}

priority = ['ground', 'block', 'pipe', 'coin', 'star', 'question', 'shell', 'big_mushroom', 'fire_flour', 'schildpad', 'mushroom', 'flag', 'fire_mario', 'mario', 'big_mario']


thresholds = {
    "mushroom1": 0.7,
    "mushroom2": 0.8,
    "mario1": 0.8,
    "mario2": 0.8,
    "mario3": 0.8,
    "mario4": 0.8,
    "mario5": 0.8,
    "mario6": 0.8,
    "mario7": 0.8,
    "mario8": 0.8,
    "mario9": 0.8,
    "mario10": 0.8,
    "mario11": 0.8,
    "mario12": 0.8,
    "question1": 0.6,
    "question2": 0.6,
    "pipe":      0.8,
    "ground1":    0.8,
    "ground2":    0.8,
    "ground3": 0.8,
    "big_mario1": 0.6,
    "big_mario2": 0.6,
    "big_mario3": 0.6,
    "big_mario4": 0.6,
    "big_mario5": 0.6,
    "big_mario6": 0.6,
    "big_mario7": 0.6,
    "fire_mario1": 0.6,
    "fire_mario2": 0.6,
    "fire_mario3": 0.6,
    "fire_mario4": 0.6,
    "big_mushroom": 0.8,
    "fire_flour1": 0.8,
    "fire_flour2": 0.8,
    "fire_flour3": 0.8,
    "flag": 0.8,
    "schildpad1": 0.8,
    "schildpad2": 0.8,
    "schildpad3": 0.8,
    "schildpad4": 0.8,
    "shell": 0.8,
    "coin": 0.8,
    "star": 0.7
}

templates = {}

for template in os.listdir('./recordings/templates/'):
    try:
        arr = np.load(f'./recordings/templates/{template}')
        key = template.replace('.npy', '')
        templates[key] = {"img" : arr, "thresh" : thresholds[key]}
    except ValueError:
        # Tries to load DS_store
        pass


def nms_boxes(boxes, scores, overlap_thresh=0.3):
    if len(boxes) == 0:
        return []

    boxes = np.array(boxes)
    scores = np.array(scores)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= overlap_thresh)[0]
        order = order[inds + 1]

    return keep


def detect_templates(frame, templates, nms_thresh=0.3):
    detections = {}

    for name, data in templates.items():
        temp = data["img"]
        threshold = data.get("thresh", 0.8)
        h, w = temp.shape

        res = cv2.matchTemplate(frame, temp, cv2.TM_CCOEFF_NORMED)
        loc = np.where(res >= threshold)

        boxes, scores = [], []
        for (x, y) in zip(loc[1], loc[0]):
            boxes.append((x, y, x + w, y + h))  # echte bounding box
            scores.append(float(res[y, x]))

        keep = nms_boxes(boxes, scores, overlap_thresh=nms_thresh)
        detections[name] = [boxes[i] for i in keep]

    return detections


def detect_one(detections):
    merged = {}

    for k, v in detections.items():
        if not v:
            continue

        base = re.sub(r'\d+$', '', k)

        if base == "mario":
            # Only keep a single Mario detection even if multiple templates hit.
            merged.setdefault(base, [v[0]])
            continue

        merged.setdefault(base, []).extend(v)

    return merged


def draw_detections(frame, detections):
    overlay = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    for name, items in detections.items():
        for box in items:
            x1, y1, x2, y2 = box
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(overlay, f"{name}", (x1, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
    return overlay


def make_state(frame):
    detections = detect_templates(frame, templates)
    detections = detect_one(detections)

    img = np.zeros((height, width), dtype=int)

    for category in priority:
        if category not in detections:
            continue
        val = category_map.get(category, 0)
        for (x1, y1, x2, y2) in detections[category]:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            gx = min(width - 1, int(cx / img_w * width))
            gy = min(height - 1, int(cy / img_h * height))
            img[gy, gx] = val

    return img, detections




