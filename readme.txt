==============================================================
Plastic Identification – Model 1 & Model 2
==============================================================

This file contains the complete implementation of **Model 1** and 
the corrected, optimized version of **Model 2**, corresponding to 
the experimental workflow described in the submitted manuscript.

This block serves as an internal README for reviewers to reproduce
all results exactly.

==============================================================
MODEL 1 — Clean Plastics Classification
==============================================================

Model 1 is designed for infrared (IR) spectra collected from
*clean, uncontaminated plastic samples*.

--------------------------------------------------------------
Pipeline Summary
--------------------------------------------------------------
1. Data Loading
   - Input dataset: `model1.npy`
   - Expected keys: 
        {
            "X": spectra_matrix (n_samples × n_wavenumbers),
            "y": labels         (n_samples,)
        }

2. Preprocessing  (as described in the manuscript)
   - Savitzky–Golay smoothing
       • window length = 15
       • polyorder = 2
   - *No SNV applied*
   - *No ICA used* in Model 1

3. PCA Dimensionality Reduction
   - Retain 99% variance
   - Number of components chosen automatically

4. Classifier
   - Random Forest
   - n_estimators = 300
   - class_weight = 'balanced'
   - random_state = 42 for full reproducibility

5. Evaluation
   - Train/val/test split (stratified when allowed)
   - Accuracy
   - Confusion matrix
   - Classification report

6. Outputs saved to `results/model1_*`
   - model1_pca.joblib
   - model1_rf.joblib
   - confusion_model1.png
   - model1_results.json

==============================================================
MODEL 2 — Oil-Contaminated Plastics Classification
==============================================================

Model 2 is designed for plastic samples contaminated with **oil**,
requiring separation of the plastic-dominant signal from mixed spectra.

This implementation includes the **corrected and optimized pipeline**
with accuracy improvements, matching the corrected design in earlier 
discussion with the author.

--------------------------------------------------------------
Pipeline Summary
--------------------------------------------------------------
1. Data Loading
   - Input: `model2.npy`
   - Same format as Model 1 (`X`, `y`)

2. ICA Decomposition
   - FastICA (n_components = 5–7)
   - For each independent component:
       • Reconstruct per-sample contribution
   - Component Selection (fixed & improved):
       • Compute correlation between mean reconstructed component
         and the median original spectrum
       • Select component with strongest correlation to plastic signal
   - This corrects the component-misselection problem and improves accuracy.

3. Preprocessing
   - SNV (Standard Normal Variate)
   - Savitzky–Golay smoothing (13-point window, polyorder = 2)
   - Matches manuscript description for Model 2.

4. PCA Dimensionality Reduction
   - Retain 99% explained variance
   - If PCA collapses to 1 dimension, automatically fall back to 
     using the SNV+SG processed spectra to avoid degenerate features.

5. Bayesian Optimization (Corrected)
   - Optimizes RF parameters:
        n_estimators, max_depth, min_samples_split
   - Uses StratifiedKFold CV
   - Only `best_params` saved; BO object is *not pickled* 
     (fixes PicklingError in original code).

6. Final Classification
   - Random Forest trained on (train + val)
   - Test on held-out 20%
   - Outputs:
       • accuracy
       • confusion matrix
       • PCA variance plot
       • feature importance

7. Outputs saved to `results/model2_*`
   - model2_ica_*.joblib
   - model2_pca.joblib
   - model2_rf_final.joblib
   - model2_summary.json
   - confusion_model2.png
   - pca_variance_model2.png
   - feature_importance_model2.png

==============================================================
INPUT DATA FORMAT (Both Models)
==============================================================

Both model1.npy and model2.npy must contain:

    {
        "X": numpy array (n_samples × n_wavenumbers),
        "y": numpy array (n_samples,)
    }

or:

    {"spectra": ..., "labels": ...}

The loader automatically detects either format.

==============================================================
REPRODUCIBILITY NOTES (For Reviewers)
==============================================================

- All random seeds fixed at SEED = 42
- All splits deterministic
- No GPU or nondeterministic operations
- ICA, PCA, RF models all exported using joblib
- Bayesian Optimization results saved as JSON
- PCA dimensionality reduction is fully deterministic

These conditions ensure full reproducibility of all results.

==============================================================
RUNNING INSTRUCTIONS
==============================================================

Run Model 1:
    python model1.py
(or)
    python combined_script.py 1

Run Model 2:
    python model2.py
(or)
    python combined_script.py 2

All outputs will be saved under the `results/` directory.

==============================================================
CONTACT
==============================================================
Author:  [Your Name]
Email:   [Your Email]
"""
