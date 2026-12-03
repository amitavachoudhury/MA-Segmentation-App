# Automated Segmentation and Quantitative Characterization of Martensite–Austenite (M–A) Constituents in Steel Microstructures

## Overview

This project presents a deep-learning-based application for the automated segmentation and quantitative characterization of Martensite–Austenite (M–A) constituents in steel microstructures using Scanning Electron Microscopy (SEM) images.

The application provides an interactive web interface built with **Streamlit**, allowing users to upload SEM images, select a segmentation model, visualize predicted M–A regions, and obtain quantitative morphological measurements.

## Key Features

- Upload SEM microstructure images in TIFF, PNG, and JPEG formats.
- Select from three trained deep-learning segmentation models.
- Generate binary segmentation masks of M–A constituents.
- Visualize predicted regions through image overlays.
- Calculate M–A area fraction.
- Identify connected M–A regions.
- Quantify morphological characteristics of individual regions.
- Download predicted segmentation masks.
- Export morphological measurements as CSV files.

## Deep Learning Models

The application supports three segmentation architectures:

1. U-Net
2. Attention U-Net
3. DeepLabV3+

The trained model checkpoints are hosted on Hugging Face and are downloaded automatically when the application loads the selected model.

**Hugging Face Model Repository:**  
https://huggingface.co/Amitava85/ma-segmentation-models

## Quantitative Characterization

The application provides the following measurements:

- M–A area fraction (%)
- Number of connected regions
- Individual region area
- Equivalent diameter
- Aspect ratio
- Perimeter
- Circularity
- Centroid coordinates
- Physical area, when valid image calibration is provided

Note: Connected components are used for region identification. Touching M–A regions may be identified as a single connected region.

## Application Architecture

The application is developed using:

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Pillow
- Streamlit
- Hugging Face Hub

## Repository Structure

```text
MA-Segmentation-App/
│
├── app.py
├── requirements.txt
├── README.md
│
└── src/
    ├── models.py
    ├── data.py
    └── quantify.py
```

## Installation and Local Execution

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/MA-Segmentation-App.git
cd MA-Segmentation-App
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

The application will open in your browser.

## Deployment

The application is designed for deployment using **Streamlit Community Cloud**.

The model checkpoints are hosted separately on Hugging Face, avoiding the need to store large model files in the GitHub repository.

## Research Dataset

The development of this project is associated with the Aachen–Heerlen Annotated Steel Microstructure Dataset.

Reference:

Iren, D., et al. (2021). A dataset of annotated steel microstructures. *Scientific Data*, 8, 140.

https://doi.org/10.1038/s41597-021-00926-7

## Important Considerations

- Predictions are generated at the model's input resolution.
- Physical measurements require appropriate pixel calibration and correct handling of image resizing and padding.
- Small regions may be excluded during connected-component analysis.
- Segmentation results should be validated against expert annotations and experimental observations before being used for scientific conclusions.

## Project Objective

The objective is to develop an accessible, automated, and quantitative framework for M–A constituent analysis in steel microstructures, supporting microstructure characterization and materials informatics research.
