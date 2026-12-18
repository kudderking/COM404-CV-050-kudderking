
# COM404 - CV-050
# PCB Defect Localisation by Template Alignment
# SIFT + RANSAC + Difference + Morphology

!pip -q install opencv-python-headless matplotlib pandas

import os
import cv2
import zipfile
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET

from google.colab import files

# ---------------- CONFIGURATION ----------------

BOARD_ID = "01"
IOU_THRESHOLD = 0.30
MIN_AREA = 8

DEFECT_CLASSES = [
    "missing_hole",
    "short",
    "spur"
]

DATA_DIR = "/content/PCB_DATASET"
RESULT_DIR = "/content/CV050_Results"

os.makedirs(RESULT_DIR, exist_ok=True)

# ---------------- UPLOAD DATASET ----------------

print("Upload PCB Defects dataset ZIP file")
uploaded = files.upload()

zip_file = next(iter(uploaded))

with zipfile.ZipFile(zip_file, "r") as z:
    z.extractall(DATA_DIR)

print("Dataset extracted.")

# ---------------- FIND DATASET DIRECTORIES ----------------

def find_folder(root, possible_names):

    for current, dirs, files_list in os.walk(root):
        for directory in dirs:
            normalized = directory.lower().replace(" ", "").replace("_", "").replace("（", "(")

            for name in possible_names:
                expected = name.lower().replace(" ", "").replace("_", "").replace("（", "(")

                if normalized == expected:
                    return os.path.join(current, directory)

    return None


def find_images(folder):

    results = []

    for root, dirs, filenames in os.walk(folder):
        for name in filenames:
            if name.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            ):
                results.append(os.path.join(root, name))

    return sorted(results)


def find_xml(folder):

    results = {}

    for root, dirs, filenames in os.walk(folder):
        for name in filenames:
            if name.lower().endswith(".xml"):
                stem = os.path.splitext(name)[0].lower()
                results[stem] = os.path.join(root, name)

    return results


def normalize_name(name):
    return (
        name.lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
    )


def locate_image_folder(root, folder_names):

    for current, dirs, filenames in os.walk(root):
        for directory in dirs:
            if normalize_name(directory) in [
                normalize_name(n) for n in folder_names
            ]:
                return os.path.join(current, directory)

    return None


def locate_annotation_folder(root):

    for current, dirs, filenames in os.walk(root):
        for directory in dirs:
            if normalize_name(directory) == "annotations":
                return os.path.join(current, directory)

    return None


defect_dir = locate_image_folder(
    DATA_DIR,
    ["images (Defective)", "images(Defective)", "images"]
)

template_dir = locate_image_folder(
    DATA_DIR,
    ["PCB_USED (Defect-free)", "PCB_USED(Defect-free)",
     "PCB_USED"]
)

annotation_dir = locate_annotation_folder(DATA_DIR)

if defect_dir is None:
    raise RuntimeError("Defective images folder not found.")

if template_dir is None:
    raise RuntimeError("Defect-free template folder not found.")

if annotation_dir is None:
    raise RuntimeError("Annotations folder not found.")

print("Defective folder:", defect_dir)
print("Template folder:", template_dir)
print("Annotation folder:", annotation_dir)

# ---------------- LOAD FILES ----------------

defect_images = find_images(defect_dir)
template_images = find_images(template_dir)
xml_files = find_xml(annotation_dir)

if not defect_images:
    raise RuntimeError("No defective images found.")

if not template_images:
    raise RuntimeError("No clean template images found.")

# ---------------- SELECT BOARD TEMPLATE ----------------

def board_number(path):

    name = os.path.basename(path)

    if len(name) >= 2 and name[:2].isdigit():
        return name[:2]

    return None


matching_templates = [
    p for p in template_images
    if board_number(p) == BOARD_ID
]

if not matching_templates:
    raise RuntimeError(
        "No clean template found for board " + BOARD_ID
    )

template_path = matching_templates[0]

template = cv2.imread(template_path)

if template is None:
    raise RuntimeError("Could not read template image.")

template_gray = cv2.cvtColor(
    template, cv2.COLOR_BGR2GRAY
)

HEIGHT, WIDTH = template_gray.shape

print("Selected template:", template_path)

# ---------------- SELECT TEST IMAGES ----------------

selected_images = []

for path in defect_images:

    filename = os.path.basename(path).lower()
    normalized = normalize_name(filename)

    if not filename.startswith(BOARD_ID + "_"):
        continue

    if any(
        normalize_name(c) in normalized
        for c in DEFECT_CLASSES
    ):
        selected_images.append(path)

if not selected_images:
    raise RuntimeError(
        "No matching test images found for board " + BOARD_ID
    )

print("Selected test images:", len(selected_images))

# ---------------- SIFT ----------------

sift = cv2.SIFT_create(nfeatures=5000)

kp_template, des_template = sift.detectAndCompute(
    template_gray, None
)

if des_template is None:
    raise RuntimeError("No SIFT features found in template.")

matcher = cv2.BFMatcher(cv2.NORM_L2)

# ---------------- READ XML ----------------

def read_xml(xml_path):

    annotations = []

    if not xml_path or not os.path.exists(xml_path):
        return annotations

    root = ET.parse(xml_path).getroot()

    for obj in root.findall(".//object"):

        label = obj.findtext("name", default="unknown").lower()

        box = obj.find("bndbox")

        if box is None:
            continue

        try:
            x1 = float(box.findtext("xmin"))
            y1 = float(box.findtext("ymin"))
            x2 = float(box.findtext("xmax"))
            y2 = float(box.findtext("ymax"))

            if x2 > x1 and y2 > y1:
                annotations.append({
                    "label": label,
                    "box": [x1, y1, x2, y2]
                })

        except (TypeError, ValueError):
            continue

    return annotations


# ---------------- BOX TRANSFORMATION ----------------

def transform_box(box, H):

    x1, y1, x2, y2 = box

    corners = np.float32([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ]).reshape(-1, 1, 2)

    transformed = cv2.perspectiveTransform(
        corners, H
    ).reshape(-1, 2)

    return [
        max(0, float(transformed[:, 0].min())),
        max(0, float(transformed[:, 1].min())),
        min(WIDTH, float(transformed[:, 0].max())),
        min(HEIGHT, float(transformed[:, 1].max()))
    ]


# ---------------- IOU ----------------

def calculate_iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2-x1) *
        max(0, y2-y1)
    )

    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


# ---------------- PROCESS IMAGES ----------------

results = []
all_predictions = 0
all_tp = 0
all_fp = 0
all_fn = 0

for image_path in selected_images:

    filename = os.path.basename(image_path)
    stem = os.path.splitext(filename)[0]

    print("\nProcessing:", filename)

    test = cv2.imread(image_path)

    if test is None:
        print("Image could not be read.")
        continue

    test_gray = cv2.cvtColor(
        test, cv2.COLOR_BGR2GRAY
    )

    kp_test, des_test = sift.detectAndCompute(
        test_gray, None
    )

    if des_test is None:
        print("No features found.")
        continue

    # Feature matching
    matches = matcher.knnMatch(
        des_template, des_test, k=2
    )

    good_matches = []

    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    if len(good_matches) < 4:
        print("Not enough matching features.")
        continue

    src = np.float32([
        kp_test[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    dst = np.float32([
        kp_template[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    # Alignment error before RANSAC
    error_before = np.mean(
        np.linalg.norm(
            src.reshape(-1, 2) -
            dst.reshape(-1, 2),
            axis=1
        )
    )

    # RANSAC Homography
    H, mask = cv2.findHomography(
        src,
        dst,
        cv2.RANSAC,
        5.0
    )

    if H is None or mask is None:
        print("Homography failed.")
        continue

    inliers = mask.ravel().astype(bool)

    if inliers.sum() < 4:
        print("Insufficient RANSAC inliers.")
        continue

    projected = cv2.perspectiveTransform(src, H)

    error_after = np.mean(
        np.linalg.norm(
            projected.reshape(-1, 2)[inliers] -
            dst.reshape(-1, 2)[inliers],
            axis=1
        )
    )

    # Warp test image
    aligned = cv2.warpPerspective(
        test_gray,
        H,
        (WIDTH, HEIGHT)
    )

    # Difference image
    difference = cv2.absdiff(
        template_gray,
        aligned
    )

    # Threshold
    _, binary = cv2.threshold(
        difference,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphology
    kernel = np.ones((3, 3), np.uint8)

    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find contours
    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    predictions = []

    output = cv2.cvtColor(
        aligned, cv2.COLOR_GRAY2BGR
    )

    for contour in contours:

        if cv2.contourArea(contour) < MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        predictions.append([
            float(x), float(y),
            float(x+w), float(y+h)
        ])

        cv2.rectangle(
            output,
            (x, y),
            (x+w, y+h),
            (0, 0, 255),
            2
        )

    # Find corresponding annotation
    xml_path = xml_files.get(stem.lower())

    if xml_path is None:
        print("Annotation XML missing:", stem)
        continue

    original_gt = read_xml(xml_path)

    ground_truth = []

    for item in original_gt:

        if any(
            normalize_name(c) in normalize_name(item["label"])
            for c in DEFECT_CLASSES
        ):

            box = transform_box(
                item["box"], H
            )

            if box[2] > box[0] and box[3] > box[1]:
                ground_truth.append(box)

    # Match detections with annotations
    used = set()
    TP = 0

    for prediction in predictions:

        best_iou = 0
        best_index = -1

        for i, gt in enumerate(ground_truth):

            if i in used:
                continue

            score = calculate_iou(
                prediction, gt
            )

            if score > best_iou:
                best_iou = score
                best_index = i

        if best_iou >= IOU_THRESHOLD:
            TP += 1
            used.add(best_index)

    FP = len(predictions) - TP
    FN = len(ground_truth) - TP

    precision = (
        TP / (TP + FP)
        if TP + FP > 0 else 0
    )

    recall = (
        TP / (TP + FN)
        if TP + FN > 0 else 0
    )

    all_tp += TP
    all_fp += FP
    all_fn += FN
    all_predictions += len(predictions)

    results.append({
        "Image": filename,
        "Ground Truth": len(ground_truth),
        "Detections": len(predictions),
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "Precision": precision,
        "Recall": recall,
        "Error Before": error_before,
        "Error After": error_after
    })

    # Save outputs
    cv2.imwrite(
        os.path.join(RESULT_DIR, stem+"_aligned.png"),
        aligned
    )

    cv2.imwrite(
        os.path.join(RESULT_DIR, stem+"_difference.png"),
        difference
    )

    cv2.imwrite(
        os.path.join(RESULT_DIR, stem+"_mask.png"),
        cleaned
    )

    cv2.imwrite(
        os.path.join(RESULT_DIR, stem+"_detections.png"),
        output
    )

    print(
        "TP:", TP,
        "FP:", FP,
        "FN:", FN
    )

# ---------------- FINAL REPORT ----------------

if not results:
    raise RuntimeError(
        "No images were successfully evaluated. "
        "Check dataset structure and XML filenames."
    )

df = pd.DataFrame(results)

df.to_csv(
    os.path.join(RESULT_DIR, "results.csv"),
    index=False
)

precision = (
    all_tp / (all_tp + all_fp)
    if all_tp + all_fp > 0 else 0
)

recall = (
    all_tp / (all_tp + all_fn)
    if all_tp + all_fn > 0 else 0
)

summary = pd.DataFrame([{
    "Images Processed": len(results),
    "TP": all_tp,
    "FP": all_fp,
    "FN": all_fn,
    "Precision": precision,
    "Recall": recall,
    "Mean Error Before": df["Error Before"].mean(),
    "Mean Error After": df["Error After"].mean(),
    "IoU Threshold": IOU_THRESHOLD
}])

summary.to_csv(
    os.path.join(RESULT_DIR, "summary.csv"),
    index=False
)

print("\n========== CV-050 RESULTS ==========")
print(summary.to_string(index=False))

# ---------------- DISPLAY EXAMPLE ----------------

first = results[0]["Image"]
stem = os.path.splitext(first)[0]

suffixes = [
    ("_aligned.png", "Aligned Image"),
    ("_difference.png", "Difference Image"),
    ("_mask.png", "Threshold + Morphology"),
    ("_detections.png", "Detected Defects")
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, (suffix, title) in zip(
    axes.ravel(), suffixes
):

    path = os.path.join(
        RESULT_DIR, stem + suffix
    )

    image = cv2.imread(path)

    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    ax.imshow(image, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "example_results.png"),
    dpi=200
)

plt.show()

# ---------------- ZIP RESULTS ----------------

shutil.make_archive(
    "/content/CV050_Results",
    "zip",
    RESULT_DIR
)

print("\nProject results exported.")

files.download(
    "/content/CV050_Results.zip"
)