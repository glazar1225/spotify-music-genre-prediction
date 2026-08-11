# Spotify Music Genre Prediction

Machine learning project for predicting Spotify track genres from audio features across **114 genre classes** and **114,000 tracks**. The project compares linear, kernel-based, and neural-network classifiers to study how model complexity affects a difficult multiclass classification problem.

## Project Overview

Spotify tracks contain measurable audio characteristics such as danceability, energy, loudness, acousticness, instrumentalness, valence, tempo, and popularity. This project uses those features to predict `track_genre` and compares three modeling approaches:

- Logistic Regression
- RBF Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP) neural network

The goal was not only to maximize accuracy, but also to understand which genres can be distinguished from audio metadata and where the models fail.

## Dataset

- **114,000 tracks**
- **114 genre classes**
- 14 numeric audio and track features used for modeling
- Source: Spotify Tracks Dataset from Kaggle

Identifier and text columns such as track ID, artist, album, and track name were excluded from the model features.

## Pipeline

1. Inspect missing values and duplicate records.
2. Remove identifier/non-modeling columns.
3. Standardize numeric features with `StandardScaler`.
4. Encode genre labels for neural-network modeling.
5. Create a stratified **80/20 train-test split** (`random_state=42`).
6. Train Logistic Regression and RBF SVM baselines.
7. Train an MLP and tune its architecture with `RandomizedSearchCV` using 3-fold cross-validation.
8. Evaluate held-out performance with accuracy, precision, recall, F1, and per-genre classification reports.

## Results

| Model | Test Accuracy | Weighted F1 |
| --- | ---: | ---: |
| Logistic Regression | 20.67% | 0.18 |
| RBF SVM | 27.69% | 0.25 |
| Tuned MLP | **32.36%** | **0.31** |

For context, uniform random guessing across 114 classes would be below 1% accuracy. Performance improved consistently as the models became capable of learning more complex nonlinear relationships.

The tuned MLP used hidden layers `(512, 256, 128)`, ReLU activation, `alpha=0.001`, learning rate `0.001`, and batch size `128`.

## Key Findings

- The nonlinear SVM substantially outperformed Logistic Regression, suggesting genre boundaries are not well represented by simple linear decision surfaces.
- The tuned MLP produced the strongest overall result at **32.36% test accuracy**.
- Per-class performance varied substantially: genres with distinctive acoustic patterns were much easier to identify than genres with overlapping characteristics.
- The gap between overall accuracy and strong performance on selected genres highlights the difficulty of large-scale multiclass genre classification from tabular audio features alone.

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Matplotlib` · `Seaborn` · `Jupyter/Google Colab`

## Repository Contents

- `Predicting_Music_Genres (9).ipynb` — complete preprocessing, modeling, tuning, and evaluation workflow
- `Predicted Music Genres Final Report (3).pdf` — written project report
- `README.md` — project overview and results

## Limitations & Future Work

The best model still reaches only about 32% accuracy, demonstrating how much genre overlap exists in the available features. Future improvements could include class-imbalance strategies, richer feature engineering, repeated cross-validation, dimensionality reduction, or models that learn directly from audio rather than relying only on tabular Spotify features.
