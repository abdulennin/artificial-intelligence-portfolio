

# Breast Cancer Classification Using Neural Networks

Author: Abdul Ennin

Course: Introduction to Artificial Intelligence, Marquette University

## Overview

This project compares a neural network and a decision tree to classify breast tumors as benign or malignant using the Wisconsin Diagnostic Breast Cancer dataset.

The objective is to investigate how neural network architecture and model training influence classification performance.

## How It Works

### 1. Prepare the Data

The dataset contains 569 observations and 30 numerical input features describing the characteristics of cell nuclei.

The data was divided into three separate groups:

- Training: Used to teach the models.
- Validation: Used to select the best neural network configuration.
- Testing: Used to evaluate the final models on unseen data.

### 2. Train a Decision Tree

A decision tree was developed using information gain and a maximum depth of three.

The model makes predictions by following a sequence of decisions based on the input characteristics.

### 3. Develop a Neural Network

A multilayer perceptron (MLP) was trained to learn relationships between the 30 input features and the classification outcome.

The network receives numerical inputs, processes them through a hidden layer, and estimates the probability of a tumor being malignant.

Two hidden-layer configurations were compared:

- 8 hidden neurons
- 32 hidden neurons

### 4. Train and Improve the Model

Both neural networks were trained for 50 epochs using the ReLU activation function and Adam optimizer.

During training, the network adjusts its weights to reduce prediction error. Training and validation losses were recorded after every epoch.

### 5. Select the Best Model

The 32-neuron model was selected because it achieved the lowest validation loss.

The final selected model was then compared against the decision tree and a majority-class baseline using the previously reserved test dataset.

## Dataset Distribution

| Partition | Benign | Malignant | Total |
|---|---:|---:|---:|
| Training | 214 | 127 | 341 |
| Validation | 71 | 43 | 114 |
| Testing | 72 | 42 | 114 |
| Total | 357 | 212 | 569 |

## Neural Network Configuration

| Parameter | Setting |
|---|---|
| Input features | 30 |
| Hidden layers | 1 |
| Hidden neurons compared | 8 and 32 |
| Activation function | ReLU |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Training epochs | 50 |

## Model Selection

| Hidden Neurons | Best Epoch | Validation Loss |
|---|---:|---:|
| 8 | 50 | 0.102015 |
| 32 | 50 | 0.076197 |

![Neural Network Learning Curves](results/mlp_loss.png)

![Neural Network Architecture](results/neural_network_architecture.png)

The learning curves demonstrate how training and validation errors change as the neural networks learn from the data.

## Test Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority-Class Baseline | 63.16% | 0.000 | 0.000 | 0.000 | 0.500 |
| Decision Tree | 93.86% | 0.973 | 0.857 | 0.911 | 0.954 |
| Neural Network (32 Neurons) | 97.37% | 0.976 | 0.952 | 0.964 | 0.996 |

## Key Findings

- The 32-neuron neural network achieved the lowest validation loss.
- The neural network outperformed both the decision tree and majority-class baseline.
- The neural network reduced false negatives from six to two compared with the decision tree.
- Separating training, validation, and testing data helped support a more reliable model evaluation.
- Neural network architecture influenced learning and predictive performance.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Multilayer Perceptron (MLP)
- Matplotlib
- Joblib
- Unit Testing

## Run the Project

Install dependencies:

python -m pip install -r requirements.txt

Run the experiment:

python src/main.py

Run the unit tests after generating the results:

python -m unittest discover -s tests -v

## Data Source

Wisconsin Diagnostic Breast Cancer dataset, available through the scikit-learn datasets library.

## Limitations

The results are based on a relatively small dataset and a single held-out test partition. Additional external validation and evaluation would be necessary to establish clinical reliability.

This project is intended for educational purposes and is not a clinical diagnostic tool.
