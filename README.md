# PatchCore AI – Industrial Visual Anomaly Detection

An industrial quality inspection application that detects unusual patterns in product images and highlights potentially defective regions using anomaly heatmaps.

**Live Demo:** https://industrial-anomaly-detection-app-arvnkr.streamlit.app/  
**GitHub Repository:** https://github.com/aslangdeb25-cmyk/industrial-anomaly-detection

## 1. Project Overview

This project implements a **PatchCore-inspired visual anomaly detection pipeline** using pretrained ResNet18 features and category-specific memory banks.

The system learns normal product appearance from training images and identifies deviations in unseen images using nearest-neighbour distance.

It is designed for industrial quality inspection and visual defect analysis.

## 2. Key Features

- Supports all 15 MVTec AD product categories.
- Uses pretrained ResNet18 for feature extraction.
- Builds category-specific memory banks from normal training images.
- Uses nearest-neighbour distance for anomaly estimation.
- Generates anomaly heatmaps for visual inspection.
- Provides an interactive Streamlit web application.
- Supports CPU-based inference.

## 3. Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- Streamlit

## 4. Dataset

The project uses the **MVTec Anomaly Detection (MVTec AD)** dataset.

It contains 15 categories:

Bottle, Cable, Capsule, Carpet, Grid, Hazelnut, Leather, Metal Nut, Pill, Screw, Tile, Toothbrush, Transistor, Wood and Zipper.

The model is trained using normal training images and evaluated on test images containing normal and anomalous samples.

## 5. Model Architecture

The pipeline consists of:

1. Image preprocessing and resizing.
2. Feature extraction using pretrained ResNet18.
3. Extraction and concatenation of intermediate feature maps.
4. Random sampling of patch embeddings.
5. Construction of category-specific memory banks.
6. Nearest-neighbour distance calculation.
7. Generation of anomaly maps and anomaly scores.

**Implementation note:** This is a simplified PatchCore-inspired implementation. It uses random patch sampling and memory-bank truncation rather than the official greedy coreset selection procedure.

## 6. Evaluation Results

The following results were obtained from the project's evaluation pipeline.

| Category | Image AUROC | Sampled Pixel AUROC |
|---|---:|---:|
| Bottle | 0.9937 | 0.9821 |
| Cable | 0.7268 | 0.9349 |
| Capsule | 0.7459 | 0.9790 |
| Carpet | 0.8459 | 0.9704 |
| Grid | 0.7009 | 0.8723 |
| Hazelnut | 0.9693 | 0.9877 |
| Leather | 0.9800 | 0.9913 |
| Metal Nut | 0.9150 | 0.9574 |
| Pill | 0.7130 | 0.9353 |
| Screw | 0.6639 | 0.9756 |
| Tile | 0.7890 | 0.8454 |
| Toothbrush | 0.8750 | 0.9890 |
| Transistor | 0.6812 | 0.8524 |
| Wood | 0.9746 | 0.9300 |
| Zipper | 0.7298 | 0.9769 |
| **Macro Average** | **0.8203** | **0.9453** |

*Note: Pixel AUROC is calculated using sampled pixels, not the complete pixel set. These are results from this implementation, not official PatchCore benchmark results.*

## 7. Web Application

The application is deployed using Streamlit Community Cloud.

Users can:
- Select a product category.
- Upload a product image.
- Run anomaly inspection.
- View the anomaly score.
- Visualize potentially anomalous regions through a heatmap.

**Open the application:** https://industrial-anomaly-detection-app-arvnkr.streamlit.app/

## 8. Project Limitations

- The implementation is PatchCore-inspired, not an exact reproduction of the original algorithm.
- Anomaly scores are not calibrated probabilities.
- No validated normal/defect decision threshold is currently configured.
- Evaluation uses sampled pixel AUROC.
- Performance may vary across product categories.
- The application is an educational prototype, not a validated industrial inspection system.

## 9. Future Improvements

- Implement official coreset selection.
- Improve anomaly localization.
- Calibrate category-specific decision thresholds.
- Optimize inference speed and memory usage.
- Expand testing on real industrial images.
- Explore integration with manufacturing quality-control workflows.

## 10. Author

**Anushka Langde**  
Production Engineering Student  
Veermata Jijabai Technological Institute (VJTI), Mumbai

---

*Developed as an academic project exploring computer vision and AI applications in industrial quality inspection.*
