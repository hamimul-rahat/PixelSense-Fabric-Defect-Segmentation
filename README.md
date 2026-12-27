# PixelSense: Fabric Defect Segmentation Using Deep Learning

PixelSense finds four kinds of fabric defect (needle marks, holes, missing yarn and stains) in phone photos, outlines them, and grades the fabric as pass, rework or reject.

CSE 445: Machine Learning, Fall 2026, North South University (Group 03).

![Demo app](results/fig_demo.jpg)

## Results

Scores on 235 test photos that the models never saw in training:

| Model | Mean IoU | Mean Dice | Defective photos caught | False alarms |
|---|---:|---:|---:|---:|
| YOLOv11-seg (cut-off 0.10) | 0.239 | 0.382 | 79.9% | 19.7% |
| U-Net | 0.304 | 0.460 | 84.0% | 15.2% |
| **DeepLabV3+** | **0.345** | **0.506** | **85.8%** | **12.1%** |

The grade from DeepLabV3+ matched the true grade on 68.5% of the test photos. More details are in the [report](report/PixelSense_Report.pdf).

![Example results](results/fig_examples.png)

## Dataset

We used [FabriD](https://data.mendeley.com/datasets/vncdwps24r) in its [Roboflow export](https://universe.roboflow.com/sabbir-ahmed-rony-s-workspace/febric-defect-detection-and-segm) (version 10, CC BY 4.0). The images are not in this repository because of their size.

In the split that comes with the export, 37% of the test photos show the same scene as a training photo. `src/group_photos.py` groups those photos, and `src/prepare_data.py` makes a new split that keeps each scene in one set. We used half of the photos: 1,017 for training, 223 for validation and 235 for testing.

## How to run

The notebooks are made for Google Colab with a T4 GPU.

1. Make a folder called `FabricDefect` in your Google Drive.
2. Download this repository, put `src`, `app`, `data` and `requirements.txt` in a folder called `fabric-defect-segmentation`, and zip that folder as `fabric-defect-segmentation.zip`.
3. Download the Roboflow export in YOLOv11 format and name it `Febric_Defect_Detection_and_Segm_yolov11_annotation_dataset_.zip`.
4. Upload both zip files to `FabricDefect`.
5. Run the notebooks in this order:
   1. `Fabric_Defect_Segmentation_YOLOv11_Colab.ipynb` trains YOLOv11-seg.
   2. `Fabric_Defect_Segmentation_Stage2_UNet_Colab.ipynb` trains U-Net and DeepLabV3+.
   3. `PixelSense_Final_Demo.ipynb` does the final checks and starts the demo app.

The trained models are not in this repository, so the demo needs the first two notebooks to be run first.

## Folders

- `notebooks`: the three Colab notebooks
- `src`: data preparation, training and testing code
- `app`: the first demo app (YOLO version)
- `data`: photo classes, scene groups and the split we used
- `results`: figures
- `report`: the project report

## Team

- Md Hamimul Haque Rahat
- Md Jubairul Alam Majumder
- Shangida Islam Lamiya
