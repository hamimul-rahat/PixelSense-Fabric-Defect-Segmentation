# PixelSense: Fabric Defect Segmentation

PixelSense finds needle marks, holes, missing yarn and stains in fabric photos, outlines them, and grades the fabric as pass, rework or reject. CSE 445 project, North South University, Fall 2026.

![Demo app](results/fig_demo.jpg)

## Results

| Model | Mean Dice | Defective photos caught | False alarms |
|---|---:|---:|---:|
| YOLOv11-seg | 0.38 | 80% | 20% |
| U-Net | 0.46 | 84% | 15% |
| **DeepLabV3+** | **0.51** | **86%** | **12%** |

Trained on 1,017 photos and tested on 235 others. Details are in the [report](report/PixelSense_Report.pdf).

## How to run

Run the notebooks in Google Colab with a T4 GPU, in this order:

1. `Fabric_Defect_Segmentation_YOLOv11_Colab.ipynb`
2. `Fabric_Defect_Segmentation_Stage2_UNet_Colab.ipynb`
3. `PixelSense_Final_Demo.ipynb`

They read the code and dataset as zip files from a Google Drive folder called `FabricDefect`.

## Dataset

[FabriD](https://data.mendeley.com/datasets/vncdwps24r), [Roboflow export](https://universe.roboflow.com/sabbir-ahmed-rony-s-workspace/febric-defect-detection-and-segm) v10 (CC BY 4.0). The photos are not included here.

## Team

Md Hamimul Haque Rahat, Md Jubairul Alam Majumder, Shangida Islam Lamiya
