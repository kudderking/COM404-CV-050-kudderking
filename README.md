
# COM404 – Project CV-050
## PCB Defect Localisation by Template Alignment

### 1. Project Description
This project implements a computer-vision pipeline for locating possible defects in Printed Circuit Boards (PCBs). A test PCB image is aligned with a clean PCB template. The aligned images are compared to identify regions that differ.

The implementation uses:
- SIFT feature detection and description.
- Brute-force feature matching with a ratio test.
- RANSAC homography for image alignment.
- Absolute image difference.
- Otsu thresholding and morphological operations.
- Contour-based defect-region detection.
- Bounding-box evaluation using Intersection over Union (IoU).

### 2. Dataset and Source
Dataset: **PCB Defects Dataset**.

Source: https://www.kaggle.com/datasets/akhatova/pcb-defects

The program expects the extracted dataset to contain:
- `images (Defective)` – defective PCB images.
- `PCB_USED (Defect-free)` – defect-free PCB images used as templates.
- `Annotations` – XML annotation files.

Folder names are searched recursively. The program selects board ID `01` and filters defective image filenames for the classes:
- `missing_hole`
- `short`
- `spur`

The script uses the first defect-free image whose filename begins with `01` as the template. The selected template must be the correct clean reference image for the same board and coordinate system.

### 3. Method
For each selected defective image, the program:

1. Reads the clean template and the test image.
2. Converts both images to grayscale.
3. Detects SIFT keypoints and descriptors.
4. Matches descriptors using a brute-force matcher and a ratio test of `0.75`.
5. Estimates a homography using RANSAC with a reprojection threshold of `5.0`.
6. Warps the test image into the template coordinate system.
7. Computes the absolute difference between the template and aligned test image.
8. Applies Otsu binary thresholding.
9. Applies morphological opening and closing with a `3 × 3` kernel.
10. Finds external contours and keeps regions with contour area of at least `8` pixels.
11. Reads the matching XML annotation file and transforms its bounding boxes using the estimated homography.
12. Matches predicted boxes to ground-truth boxes using IoU ≥ `0.30`.

### 4. Evaluation
The program reports:
- **TP (True Positives):** predicted boxes matched to an unused ground-truth box at IoU ≥ 0.30.
- **FP (False Positives):** predicted boxes that were not matched.
- **FN (False Negatives):** ground-truth boxes that were not matched.
- **Precision:** `TP / (TP + FP)`.
- **Recall:** `TP / (TP + FN)`.

It also reports the mean point-matching distance before RANSAC and the mean reprojection error after RANSAC, measured in pixels.

These measurements are calculated only for images that complete the processing and have a matching XML annotation file. They are not guaranteed to represent final benchmark performance until the dataset structure, template selection, and annotation coordinate system have been verified.

### 5. How to Run
1. Open Google Colab: https://colab.research.google.com/
2. Create a new notebook.
3. Paste the complete Python script into one code cell.
4. Run the cell.
5. When prompted, upload the original dataset ZIP file.
6. When prompted, upload the clean golden-template image for board `01`.
7. After processing, download `CV050_Results.zip`.

Required Python packages are installed by the script:
- OpenCV
- NumPy
- Pandas
- Matplotlib

### 6. Output Files
The program creates the `CV050_Results` folder and exports it as `CV050_Results.zip`.

For each successfully processed test image, it saves:
- `<image_name>_aligned.png` – aligned grayscale test image.
- `<image_name>_difference.png` – absolute difference image.
- `<image_name>_mask.png` – thresholded and morphologically processed mask.
- `<image_name>_detections.png` – detected regions marked with red rectangles.

It also saves:
- `results.csv` – per-image detections, TP, FP, FN, precision, recall, and alignment errors.
- `summary.csv` – aggregated evaluation metrics.
- `example_results.png` – a four-panel visualization of one processed image.

### 7. Limitations
- The script assumes the dataset contains the folder names and XML annotation format described above.
- It selects the first matching clean template for board `01`; this must be checked to ensure it is the correct reference.
- The filename-based class filter must match the actual naming convention in the downloaded dataset.
- Difference-based detection can identify normal image variations, lighting changes, registration errors, or texture differences as candidate defects.
- The contour-area threshold is fixed at 8 pixels and may require tuning.
- The XML annotations must describe the defective image in the coordinate system expected by the script. The script transforms annotation boxes with the estimated homography; this assumption must be validated against the dataset's annotation convention.
- The program evaluates bounding boxes, not defect classification accuracy by class.
- Results depend on image quality, feature matching, template suitability, and annotation correctness.

### 8. Use of Artificial Intelligence
AI assistance was used to help draft and organize parts of the code and project documentation. The implementation and its results must be tested and understood by the student before submission.
