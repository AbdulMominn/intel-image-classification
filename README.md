# Intel Image Classification

A PyTorch image-classification project exploring ResNet18 and EfficientNet-B0 models.

## Overview

The project prepares image datasets, trains classification models and reviews their behavior and evaluation results in notebooks.

## Technology stack

- Python, PyTorch and Torchvision
- NumPy
- Jupyter notebooks

## Workflow

1. Explore the image data and class distribution.
2. Prepare training and validation datasets with image transforms.
3. Train and compare model configurations.
4. Review model explanations and evaluation results.

## Dataset layout

The preparation code expects matching class directories under `train` and `val`

```text
dataset/
  train/
    class_name/
  val/
    class_name/
```

The class-to-index mapping must match between the two splits. Review the notebook paths before running training.

## Setup

No root dependency manifest was found. Install the core libraries used by the preparation code and notebooks in a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch torchvision jupyter
```

The notebooks may require additional packages. For GPU training, use a PyTorch installation compatible with your hardware and drivers.

## Run

From the repository root

```bash
jupyter notebook
```

Follow the numbered folders for data exploration, training, model explanation and evaluation. Review notebook inputs and output paths before execution.

## Project structure

```text
1. Data Understanding And Exploration/
2. Model Training and Optimization/
3. Model Explanation/
4. Evaluation And Analisys/
src/          Data preparation utilities
dataset/      Image data
DataAI5_Team16_Deep_Learning_Project/  Reporting and saved models
```
