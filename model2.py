"""
Model 2
Pipeline: ICA(5) + SNV + Savitzky-Golay(13,2) + PCA(95%) + Bayesian Optimized RandomForest
Input: model2.npy (dict: {'spectra','labels','wavelengths'})
"""

import os, warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter
from sklearn.decomposition import FastICA, PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from skopt import BayesSearchCV
from skopt.space import Integer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import pandas as pd

# ---------------- Config ----------------
NPY_PATH = "model2.npy"
RANDOM_STATE = 42
ICA_N_COMPONENTS = 5
SAVGOL_WINDOW = 13
SAVGOL_POLY = 2
PCA_VAR = 0.95
RESULT_DIR = "results_model2"
os.makedirs(RESULT_DIR, exist_ok=True)

# ---------------- Helper functions ----------------
def SNV_transform(X):
    mu = X.mean(axis=1, keepdims=True)
    sigma = X.std(axis=1, ddof=1, keepdims=True)
    sigma[sigma == 0] = 1
    return (X - mu) / sigma

def apply_savgol(X, window_length=SAVGOL_WINDOW, polyorder=SAVGOL_POLY):
    if window_length % 2 == 0:
        window_length += 1
    if window_length >= X.shape[1]:
        window_length = X.shape[1] - 1 if (X.shape[1] - 1) % 2 == 1 else X.shape[1] - 2
    return savgol_filter(X, window_length=window_length, polyorder=polyorder, axis=1)

def band_energy(spec, wavenumbers, low, high):
    idx = np.where((wavenumbers >= low) & (wavenumbers <= high))[0]
    if len(idx) == 0:
        return 0
    return np.mean(np.abs(spec[idx]))

# ---------------- Main ----------------
def main():
    # === Load data ===
    data = np.load(NPY_PATH, allow_pickle=True).item()
    X_all = np.array(data["spectra"])
    y_all = np.array(data["labels"])
    wavenumbers = np.array(data["wavelengths"])
    n_samples, n_waves = X_all.shape
    print(f"Loaded oily.npy -> spectra: {X_all.shape}, labels: {len(np.unique(y_all))} classes")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y_all)
    class_names = le.classes_

    # === Stratified split (fix class mismatch) ===
    idxs = np.arange(n_samples)
    idx_temp, idx_test = train_test_split(idxs, test_size=0.2, stratify=y_enc, random_state=RANDOM_STATE)
    val_fraction_of_temp = 0.25  # 0.25 of remaining = 0.2 overall
    idx_train, idx_val = train_test_split(idx_temp, test_size=val_fraction_of_temp,
                                          stratify=y_enc[idx_temp], random_state=RANDOM_STATE)

    X_train, X_val, X_test = X_all[idx_train], X_all[idx_val], X_all[idx_test]
    y_train, y_val, y_test = y_enc[idx_train], y_enc[idx_val], y_enc[idx_test]
    print(f"Stratified split sizes -> train: {X_train.shape[0]}, val: {X_val.shape[0]}, test: {X_test.shape[0]}")
    from collections import Counter
    print("Train class counts:", Counter(y_train))
    print("Validation class counts:", Counter(y_val))
    print("Test class counts:", Counter(y_test))

    # === ICA improved ===
    print("Running FastICA (n_components=5, whitened)...")
    X_scaled = StandardScaler().fit_transform(X_all)
    ica = FastICA(n_components=ICA_N_COMPONENTS, whiten='unit-variance',
                  random_state=RANDOM_STATE, max_iter=3000, tol=1e-5)
    S_all = ica.fit_transform(X_scaled)
    A = ica.mixing_
    component_spectra = A.T
    print("ICA done. component_spectra:", component_spectra.shape)

    # Determine oil & plastic components
    energies = np.array([band_energy(spec, wavenumbers, 1700, 1760) +
                         band_energy(spec, wavenumbers, 2800, 2950)
                         for spec in component_spectra])
    oil_idx = np.argmax(energies)
    plastic_idx = [i for i in range(ICA_N_COMPONENTS) if i != oil_idx]
    print("Oil component:", oil_idx, "Plastic components:", plastic_idx)

    # Reconstruct plastic spectra
    X_plastic_est = np.zeros_like(X_all)
    for idx in plastic_idx:
        X_plastic_est += np.outer(S_all[:, idx], A[:, idx])
    print("Reconstructed plastic spectra:", X_plastic_est.shape)

    # Apply splits to reconstructed spectra
    Xp_train, Xp_val, Xp_test = X_plastic_est[idx_train], X_plastic_est[idx_val], X_plastic_est[idx_test]

    # === Preprocessing ===
    print("Applying SNV + Savitzky-Golay(13,2)...")
    Xp_train = apply_savgol(SNV_transform(Xp_train))
    Xp_val   = apply_savgol(SNV_transform(Xp_val))
    Xp_test  = apply_savgol(SNV_transform(Xp_test))

    # === PCA ===
    print("Running PCA to retain 95% variance...")
    pca = PCA(n_components=PCA_VAR, svd_solver='full', random_state=RANDOM_STATE)
    Xp_train_pca = pca.fit_transform(Xp_train)
    Xp_val_pca   = pca.transform(Xp_val)
    Xp_test_pca  = pca.transform(Xp_test)
    print(f"PCA components used: {Xp_train_pca.shape[1]}")
    print("Explained variance ratio (first 10):", pca.explained_variance_ratio_[:10])

    # === RF + Bayesian Optimization ===
    print("Running Bayesian Optimization for RF...")
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    search_space = {
        'n_estimators': Integer(100, 500),
        'max_depth': Integer(5, 50),
        'min_samples_split': Integer(2, 10),
        'min_samples_leaf': Integer(1, 5)
    }
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    opt = BayesSearchCV(rf, search_space, n_iter=30, cv=cv, scoring='accuracy',
                        n_jobs=-1, random_state=RANDOM_STATE)
    opt.fit(Xp_train_pca, y_train)
    best_rf = opt.best_estimator_
    print("Best RF params:", opt.best_params_)

    # === Evaluation ===
    for name, Xset, yset in [("Validation", Xp_val_pca, y_val),
                             ("Test", Xp_test_pca, y_test)]:
        y_pred = best_rf.predict(Xset)

        labels_all = list(range(len(class_names)))
        print(f"\n{name} set report:")
        print(classification_report(yset, y_pred, labels=labels_all,
                                    target_names=class_names, zero_division=0))
        acc = accuracy_score(yset, y_pred)
        print(f"{name} accuracy: {acc:.4f}")

        if name == "Test":
            cm = confusion_matrix(yset, y_pred, labels=labels_all)
            plt.figure(figsize=(9,7))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=class_names, yticklabels=class_names)
            plt.xlabel("Predicted"); plt.ylabel("True")
            plt.title(f"Confusion Matrix ({name}) acc={acc:.2f}")
            plt.tight_layout()
            plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix_test_v3.png"), dpi=300)
            plt.close()

            print("\nCalculating Likelihood Ratios for Test set...")
            # 1. Get class probabilities
            y_probas = best_rf.predict_proba(Xset)

            # 2. Calculate Likelihood Ratios
            likelihood_ratios = []
            for i in range(len(yset)):
                true_class_idx = yset[i]
                true_class_proba = y_probas[i, true_class_idx]

                # Find the highest probability for a wrong class
                probas_wrong_classes = np.delete(y_probas[i], true_class_idx)
                max_wrong_proba = np.max(probas_wrong_classes)

                # Avoid division by zero
                if max_wrong_proba == 0:
                    # If all other probabilities are zero, assign a large LR
                    lr = 1000
                else:
                    lr = true_class_proba / max_wrong_proba

                likelihood_ratios.append(lr)

            # 3. Visualize the distribution of Likelihood Ratios per class
            lr_data = {'True Class': le.inverse_transform(yset), 'Likelihood Ratio': likelihood_ratios}
            df_lr = pd.DataFrame(lr_data)

            df_lr['Log Likelihood Ratio'] = np.log10(df_lr['Likelihood Ratio'])

            plt.figure(figsize=(12, 8))
            sns.boxplot(x='Log Likelihood Ratio', y='True Class', data=df_lr, order=class_names)
            plt.axvline(x=np.log10(1), color='r', linestyle='--', label='LR=1 (Uncertainty Threshold)')
            plt.xlabel("Log10(Likelihood Ratio)")
            plt.ylabel("True Plastic Class")
            plt.title("Likelihood Ratio Distribution per Class (Test Set)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(RESULT_DIR, "likelihood_ratio_boxplot.png"), dpi=300)
            plt.close()

    # === Save artifacts ===
    joblib.dump({
        'ica': ica,
        'pca': pca,
        'rf_model': best_rf,
        'label_encoder': le,
        'wavenumbers': wavenumbers,
        'plastic_components': plastic_idx
    }, os.path.join(RESULT_DIR, "model2_artifacts_v3.joblib"))
    print("Artifacts saved to", RESULT_DIR)
    print("All done ✅")

if __name__ == "__main__":
    main()
