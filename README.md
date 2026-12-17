# PatchCore AI – Industrial Visual Anomaly Detection

An industrial quality inspection application that detects unusual patterns in product images and highlights potentially defective regions using anomaly heatmaps.

## Project Overview

This project implements a **PatchCore-inspired anomaly detection pipeline** using pretrained ResNet18 features and category-specific memory banks.

It is designed to identify deviations from normal product appearance using the MVTec AD dataset.

## Key Features

- Supports all 15 MVTec AD product categories.
- Extracts image features using pretrained ResNet18.
- Builds memory banks from normal training images.
- Uses nearest-neighbour distance to estimate anomalies.
- Generates anomaly heatmaps for visual inspection.
- Provides an interactive Streamlit web application.
- Runs on CPU.

## Product Categories

Bottle, Cable, Capsule, Carpet, Grid, Hazelnut, Leather, Metal Nut, Pill, Screw, Tile, Toothbrush, Transistor, Wood and Zipper.

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pillow

## Evaluation

The model was evaluated on the MVTec AD test images.

| Category | Image AUROC | Pixel AUROC (sampled) |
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

**Note:** Pixel AUROC values are based on sampled pixels. These are results from this implementation and should not be presented as official PatchCore benchmark results.

## Project Structure

```text
mvtec_anomaly_detection/
├── app.py
├── patchcore_mvtec.py
├── preprocessing.py
├── train.py
├── evaluate.py
├── main.py
├── requirements.txt
├── patchcore_models/
├── patchcore_results/
└── README.md
```

The MVTec AD dataset is not included in this repository.

## How to Run

1. Install Python 3.11.
2. Install the required dependencies.
3. Download the MVTec AD dataset separately if you want to retrain or reevaluate the model.
4. Ensure the trained memory-bank files are available in `patchcore_models`.
5. Start the application:

```bash
streamlit run app.py
```

## Limitations

- This is a PatchCore-inspired implementation, not an exact reproduction of the original PatchCore algorithm.
- The model currently uses CPU inference.
- Performance varies across product categories.
- Anomaly scores are not calibrated probabilities of defects.

## Future Improvements

- Improve memory-bank sampling.
- Add defect localization evaluation and threshold calibration.
- Optimize inference speed.
- Deploy the application online.
- Improve the user interface and inspection reporting.

## Author

Developed as a second-year engineering and machine learning project.
