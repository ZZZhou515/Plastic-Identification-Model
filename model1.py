#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible pipeline for:
 - Model 1 (clean plastics): S-G 15 + PCA (99%) + BO-RF (cv=10)
Outputs:
 - saved models/plots in ./results
 - prints evaluation metrics (train/val/test)
Author: Revised for strict reproducibility and clarity
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA, FastICA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from bayes_opt import BayesianOptimization
import joblib
import pandas as pd
# -------------------------
# Config
# -------------------------
SEED = 42
np.random.seed(SEED)

DATA_FILE = "model1.npy"
RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)

LABELS_ORDER = ['ABS','PA','PC','PE','PET','PP','PS','PTFE','PU','PVC']

# -------------------------
# Utility functions
# -------------------------
def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.dtype == object:
        try:
            data = data.item()
        except Exception:
            pass
    if isinstance(data, dict):
        spectra = np.array(data['spectra'])
        labels = np.array(data['labels'])
    else:
        raise ValueError("Unsupported npy structure. Expect a dict-like {'spectra', 'labels'}.")
    if spectra.ndim != 2:
        raise ValueError(f"spectra expected 2D (n_samples, n_features), got {spectra.shape}")
    if labels.shape[0] != spectra.shape[0]:
        raise ValueError("labels length and spectra n_samples mismatch.")
    return spectra, labels

def snv(spectrum):
    """Standard Normal Variate per-row"""
    m = spectrum.mean()
    s = spectrum.std()
    if s == 0:
        return spectrum - m
    return (spectrum - m) / s

def preprocess_spectra(spectra, model_type=1):
    """
    model_type:
      1 -> clean plastics: S-G 15 points (paper)
    """
    sg_window = 15  # paper: 15-point SG filter for clean plastics
    polyorder = 2

    processed = []
    for row in spectra:
        # Model 1: only apply Savitzky–Golay on raw spectrum
        r_s = savgol_filter(row, window_length=sg_window, polyorder=polyorder, mode='interp')
        processed.append(r_s)

    return np.vstack(processed)

def ica_extract_plastic_component(spectra, n_components=3):
    # Fit ICA
    ica = FastICA(n_components=n_components, random_state=SEED, max_iter=1000)
    ica.fit(spectra)  # spectra: n_samples x n_features
    S = ica.transform(spectra)            # n_samples x n_components (source signals per sample)
    mixing = ica.mixing_                  # n_features x n_components
    # Reconstruct per-component contributions (n_samples x n_features for each comp):
    n_samples, n_features = spectra.shape
    comps_reconstructed = []
    for i in range(S.shape[1]):
        comp_i = np.outer(S[:, i], mixing[:, i])  # shape (n_samples, n_features)
        comps_reconstructed.append(comp_i)
    comps_reconstructed = np.array(comps_reconstructed)  # shape (n_components, n_samples, n_features)

    # Heuristic selection: compare the mean reconstructed spectrum (across samples) to the median original spectrum
    median_orig = np.median(spectra, axis=0)
    corrs = []
    for i in range(comps_reconstructed.shape[0]):
        mean_rec = comps_reconstructed[i].mean(axis=0)
        # Pearson correlation:
        num = np.corrcoef(mean_rec, median_orig)[0,1]
        if np.isnan(num):
            num = 0.0
        corrs.append(num)
    corrs = np.array(corrs)
    selected_idx = int(np.argmax(np.abs(corrs)))  # pick component most correlated with median original (abs)
    plastic_component = comps_reconstructed[selected_idx]  # shape (n_samples, n_features)
    return plastic_component, selected_idx, ica

# -------------------------
# Bayesian Optimization wrapper for RF
# -------------------------
def bayes_opt_rf(X, y, init_points=5, n_iter=25, pbounds=None):
    if pbounds is None:
        pbounds = {
            'n_estimators': (50, 300),
            'max_depth': (5, 50),
            'min_samples_split': (2, 10)
        }
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)

    def rf_cv(n_estimators, max_depth, min_samples_split):
        n_estimators = int(round(n_estimators))
        max_depth = int(round(max_depth))
        min_samples_split = int(round(min_samples_split))
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth > 0 else None,
            min_samples_split=min_samples_split,
            random_state=SEED,
            n_jobs=-1
        )
        scores = cross_val_score(clf, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        return scores.mean()

    optimizer = BayesianOptimization(
        f=rf_cv,
        pbounds=pbounds,
        random_state=SEED,
        verbose=2
    )
    optimizer.maximize(init_points=init_points, n_iter=n_iter)
    best = optimizer.max['params']
    # cast to ints
    best_params = {
        'n_estimators': int(round(best['n_estimators'])),
        'max_depth': int(round(best['max_depth'])),
        'min_samples_split': int(round(best['min_samples_split']))
    }
    return best_params, optimizer

# -------------------------
# Main pipeline
# -------------------------
def run_pipeline(model_type=1, ica_components=3):
    """
    model_type: 1 (clean plastics)
    """
    print("Loading data...")
    spectra, labels = load_data(DATA_FILE)
    print("Data shapes:", spectra.shape, labels.shape)
    print("Class distribution:", Counter(labels))
    working_spectra = spectra.copy()

    # --- Preprocess (SNV + S-G for model2; S-G15 for model1)
    print("Preprocessing spectra...")
    processed = preprocess_spectra(working_spectra, model_type=model_type)
    print("Processed shape:", processed.shape)

    # --- PCA 99% variance
    print("Applying PCA (retain 99% variance)...")
    pca = PCA(n_components=0.99, svd_solver='full', random_state=SEED)
    X_pca = pca.fit_transform(processed)
    print(f"PCA retained {X_pca.shape[1]} components; explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")
    joblib.dump(pca, RESULT_DIR / "pca.joblib")

    # --- Split data into train(60), val(20), test(20) stratified
    print("Splitting data into train/val/test (6:2:2) stratified...")
    X_temp, X_test, y_temp, y_test = train_test_split(X_pca, labels, test_size=0.2, stratify=labels, random_state=SEED)
    # Now split X_temp into train (0.75 of temp -> 0.6 overall) and val (0.25 -> 0.2 overall)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=SEED)
    print("Shapes:", X_train.shape, X_val.shape, X_test.shape)
    print("Train class counts:", Counter(y_train))
    print("Validation class counts:", Counter(y_val))
    print("Test class counts:", Counter(y_test))
        # --- Bayesian Optimization on TRAIN only with 10-fold CV (as paper)
    print("Starting Bayesian Optimization (on training set with 10-fold CV)...")
    best_params, optimizer = bayes_opt_rf(X_train, y_train, init_points=5, n_iter=20)
    print("Best hyperparameters (from BO):", best_params)
    # Save just parameters (not optimizer object)
    with open(RESULT_DIR / "bo_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    # --- Retrain final model on TRAIN+VAL (paper: after hyperparam selection use full training data)
    print("Retraining final RandomForest on train+val with best hyperparameters...")
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])
    rf = RandomForestClassifier(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'] if best_params['max_depth'] > 0 else None,
        min_samples_split=best_params['min_samples_split'],
        random_state=SEED,
        n_jobs=-1
    )
    rf.fit(X_trainval, y_trainval)
    joblib.dump(rf, RESULT_DIR / "rf_final.joblib")
    # --- Evaluate
    def evaluate_and_report(model, X, y, name="Test"):
        y_pred = model.predict(X)
        acc = accuracy_score(y, y_pred)
        print(f"== {name} Accuracy: {acc*100:.2f}% ==")
        print(classification_report(y, y_pred, zero_division=0))
        cm = confusion_matrix(y, y_pred)
        return acc, cm, y_pred

    acc_train, cm_train, _ = evaluate_and_report(rf, X_trainval, y_trainval, name="Train+Val")
    acc_test, cm_test, y_pred_test = evaluate_and_report(rf, X_test, y_test, name="Independent Test")

    # --- Save confusion matrix figure with label mapping (if possible)
    try:
        disp_labels = LABELS_ORDER
        if len(np.unique(labels)) != len(disp_labels):
            disp_labels = [str(i) for i in np.unique(labels)]
    except Exception:
        disp_labels = [str(i) for i in np.unique(labels)]

    plt.figure(figsize=(8,6))
    import seaborn as sns
    sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues', xticklabels=disp_labels, yticklabels=disp_labels)
    plt.xlabel("Predicted label"); plt.ylabel("True label")
    plt.title(f"Confusion Matrix – Test Set (model_type={model_type})")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"confusion_matrix_model{model_type}.png", dpi=300)
    plt.close()

    print("\nCalculating Likelihood Ratios for Model 1 Test set...")
    # 1. Get class probabilities
    y_probas_test = rf.predict_proba(X_test)
    unique_labels = sorted(list(set(y_trainval)))  # Use train+val labels to be safe
    label_to_idx = {label: i for i, label in enumerate(unique_labels)}

    # 2. Calculate Likelihood Ratios
    likelihood_ratios = []
    for i in range(len(y_test)):
        true_class_str = y_test[i]
        true_class_idx = label_to_idx[true_class_str]
        true_class_proba = y_probas_test[i, true_class_idx]

        # Find the highest probability for a wrong class
        probas_wrong_classes = np.delete(y_probas_test[i], true_class_idx)
        max_wrong_proba = np.max(probas_wrong_classes)

        # Avoid division by zero
        if max_wrong_proba == 0:
            lr = 1000
        else:
            lr = true_class_proba / max_wrong_proba

        likelihood_ratios.append(lr)

    # 3. Visualize the distribution
    lr_data = {'True Class': y_test, 'Likelihood Ratio': likelihood_ratios}
    df_lr = pd.DataFrame(lr_data)
    df_lr['Log Likelihood Ratio'] = np.log10(df_lr['Likelihood Ratio'])

    plt.figure(figsize=(12, 8))
    # Use LABELS_ORDER from your config to ensure consistent ordering
    sns.boxplot(x='Log Likelihood Ratio', y='True Class', data=df_lr, order=LABELS_ORDER)
    plt.axvline(x=np.log10(1), color='r', linestyle='--', label='LR=1 (Uncertainty Threshold)')
    plt.xlabel("Log10(Likelihood Ratio)")
    plt.ylabel("True Plastic Class")
    plt.title("Likelihood Ratio Distribution per Class (Model 1 - Clean Plastics)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "likelihood_ratio_boxplot_model1.png", dpi=300)
    plt.close()

    # Feature importance (in PCA space) - show sorted
    fi = rf.feature_importances_
    idx = np.argsort(fi)[::-1]
    plt.figure(figsize=(10,4))
    plt.bar(range(len(fi)), fi[idx])
    plt.title("Feature importance (RF on PCA features)")
    plt.xlabel("Feature rank"); plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"feature_importance_model{model_type}.png", dpi=300)
    plt.close()

    # Save numeric results
    results = {
        "model_type": int(model_type),
        "best_params": best_params,
        "acc_trainval": float(acc_train),
        "acc_test": float(acc_test),
        "confusion_matrix_test": cm_test.tolist()
    }
    with open(RESULT_DIR / f"results_model{model_type}.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Saved results and models to", RESULT_DIR)
    return results


# -------------------------
# Run both models optionally
# -------------------------
if __name__ == "__main__":
    # You can run from command line: python test_reproducible.py 1  (or 2)
    model_to_run = 2 if (len(sys.argv) > 1 and sys.argv[1] == "2") else 1
    print("Running model_type =", model_to_run)
    res = run_pipeline(model_type=model_to_run, ica_components=3)
    print("Done. Summary:", res)
