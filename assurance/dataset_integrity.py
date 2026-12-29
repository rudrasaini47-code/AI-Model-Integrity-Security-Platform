"""Training dataset screening: file validity, exact/perceptual duplicates,
image metadata, class counts, and optional COCO/YOLO annotation checks.

These are screening signals, not proof of poisoning or malicious intent.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import math
import numpy as np
from PIL import Image, UnidentifiedImageError
from .utils import write_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _read_image(path):
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        width, height = im.size
        mode = im.mode
        # Difference hash (dHash): compact perceptual fingerprint.
        small = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
        bits = (small[:, 1:] > small[:, :-1]).flatten()
        phash = format(sum((1 << i) for i, bit in enumerate(bits) if bit), "016x")
    return width, height, mode, phash

def _scan_images(root):
    paths = sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise ValueError(f"No supported images found under {root}")
    rows, corrupt = [], []
    for p in paths:
        rel = str(p.relative_to(root))
        try:
            w, h, mode, ph = _read_image(p)
            rows.append({
                "path": rel, "sha256": _sha256(p), "width": w, "height": h,
                "mode": mode, "perceptual_hash": ph,
                "class_name": p.parent.name if p.parent != Path(root) else None
            })
        except (UnidentifiedImageError, OSError, ValueError,SyntaxError) as exc:
            corrupt.append({"path": rel, "reason": str(exc)})
    return rows, corrupt

def _duplicate_groups(rows, hamming_threshold=4):
    exact = defaultdict(list)
    for r in rows:
        exact[r["sha256"]].append(r["path"])
    exact_groups = [v for v in exact.values() if len(v) > 1]

    # Greedy grouping of perceptually similar images. This is intentionally
    # simple for a starter project; large datasets should use indexed search.
    parsed = [(r["path"], int(r["perceptual_hash"], 16)) for r in rows]
    used = set()
    perceptual_groups = []
    for i, (path_i, hash_i) in enumerate(parsed):
        if path_i in used:
            continue
        group = [path_i]
        for path_j, hash_j in parsed[i + 1:]:
            distance = (hash_i ^ hash_j).bit_count()
            if path_j not in used and distance <= hamming_threshold:
                group.append(path_j)
        if len(group) > 1:
            used.update(group)
            perceptual_groups.append(group)
    return exact_groups, perceptual_groups

def _check_coco(annotation_path):
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    image_ids = {img["id"] for img in data.get("images", [])}
    category_ids = {cat["id"] for cat in data.get("categories", [])}
    missing_images, unknown_categories, invalid_boxes = [], [], []
    sizes = {i["id"]: (i.get("width"), i.get("height")) for i in data.get("images", [])}
    for ann in data.get("annotations", []):
        if ann.get("image_id") not in image_ids:
            missing_images.append(ann.get("id"))
        if ann.get("category_id") not in category_ids:
            unknown_categories.append(ann.get("id"))
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            invalid_boxes.append(ann.get("id"))
        else:
            x, y, w, h = bbox
            W, H = sizes.get(ann.get("image_id"), (None, None))
            if W and H and (x < 0 or y < 0 or x + w > W + 1 or y + h > H + 1):
                invalid_boxes.append(ann.get("id"))
    return {
        "format": "COCO",
        "image_count": len(image_ids),
        "category_count": len(category_ids),
        "annotation_count": len(data.get("annotations", [])),
        "annotations_with_missing_image": missing_images[:100],
        "annotations_with_unknown_category": unknown_categories[:100],
        "invalid_or_nonpositive_bbox": invalid_boxes[:100]
    }

def _check_yolo(labels_dir, classes_file=None):
    labels_dir = Path(labels_dir)
    files = sorted(labels_dir.rglob("*.txt"))
    class_names = None
    if classes_file:
        class_names = [x.strip() for x in Path(classes_file).read_text(encoding="utf-8").splitlines() if x.strip()]
    invalid, class_counts, empty = [], Counter(), []
    for file in files:
        lines = [x.strip() for x in file.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not lines:
            empty.append(str(file))
        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            try:
                if len(parts) != 5:
                    raise ValueError("Expected 5 fields: class x_center y_center width height")
                cls = int(parts[0])  # rejects values such as 1.7
                vals = [float(v) for v in parts[1:]]
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError("Box contains nan or inf")
                x, y, w, h = vals
                if cls < 0 or any(v < 0 or v > 1 for v in vals) or w <= 0 or h <= 0:
                    raise ValueError("Class or normalized box values out of range")
                if min(x - w / 2, y - h / 2) < -1e-6 or max(x + w / 2, y + h / 2) > 1 + 1e-6:
                    raise ValueError("Box extends outside image")
                if class_names is not None and cls >= len(class_names):
                    raise ValueError("Class index exceeds classes file")
                class_counts[cls] += 1
            except Exception as exc:
                invalid.append({"file": str(file), "line": line_no, "reason": str(exc)})
    return {
        "format": "YOLO",
        "label_file_count": len(files),
        "object_count_by_class_id": dict(class_counts),
        "empty_label_files": empty[:100],
        "invalid_labels": invalid[:100],
        "classes_file": str(classes_file) if classes_file else None
    }
    
def assess_dataset(image_dir, output_path, coco_json=None, yolo_labels=None,
                   yolo_classes=None, phash_threshold=4):
    rows, corrupt = _scan_images(image_dir)
    exact_groups, perceptual_groups = _duplicate_groups(rows, phash_threshold)
    class_counts = Counter(r["class_name"] for r in rows if r["class_name"])
    dimensions = Counter(f'{r["width"]}x{r["height"]}' for r in rows)
    report = {
        "module": "training_data_integrity",
        "status": "REVIEW" if (corrupt or exact_groups or perceptual_groups) else "NO_BASIC_ANOMALY_FOUND",
        "image_directory": str(image_dir),
        "total_image_files": len(rows) + len(corrupt),
        "valid_images": len(rows),
        "corrupt_or_unreadable_images": corrupt,
        "exact_duplicate_groups": exact_groups,
        "perceptual_duplicate_groups": perceptual_groups,
        "perceptual_hash_hamming_threshold": phash_threshold,
        "class_folder_counts": dict(class_counts),
        "image_dimensions": dict(dimensions),
        "coco_annotation_check": _check_coco(coco_json) if coco_json else None,
        "yolo_annotation_check": _check_yolo(yolo_labels, yolo_classes) if yolo_labels else None,
        "limitations": [
            "Duplicates, unusual dimensions and annotation errors are screening signals, not proof of poisoning.",
            "This version does not infer semantic label correctness.",
            "Perceptual duplicate grouping is greedy and intended for small/medium prototype datasets.",
            "COCO annotation checks do not verify that image pixels match the annotations.",
            "YOLO checks validate label syntax and normalized box ranges, not object-label correctness.",
            "Class-folder counts are inferred from immediate parent folder names."
        ]
    }
    write_json(output_path, report)
    return report
