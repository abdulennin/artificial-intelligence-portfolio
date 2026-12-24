# Homework 09 — Exercise 5

## Setup and commands

Python version: 3.13.9

From the homework09 folder, run:

```bash
python -m pip install -r requirements.txt
python src/main.py
python -m unittest discover -s tests -v
```

## Data and model selection

The experiment uses the scikit-learn Wisconsin Diagnostic Breast Cancer
dataset. Malignant is the positive class. The stratified split used seed 42
and produced 341 training, 114 validation, and 114 test rows. The experiment
reuses the original row indices in `results/partition_indices.csv`.

Both MLP widths reached their lowest validation loss at epoch 50. I selected
the 32-unit model because its validation loss was 0.076197, compared with
0.102015 for the 8-unit model.

## Outputs

The script saves the class counts, label mapping, test metrics and confusion
matrix counts, epoch loss history, loss plot, model selection, and fitted MLP
checkpoints in `results/`. The selected MLP is saved with its fitted scaler.