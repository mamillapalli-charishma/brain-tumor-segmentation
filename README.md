@'

# Robust and Explainable Brain Tumor Segmentation Using Uncertainty-Aware Deep Learning

A research-oriented brain tumor segmentation system using 3D deep learning, uncertainty estimation, and visual explainability. It provides an interactive Streamlit dashboard for MRI segmentation and experiment visualization.

> **Research prototype:** This project is intended for academic research. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

## 1. Project Overview

Brain tumor segmentation from MRI scans is a challenging medical image analysis task. Deep learning models can identify tumor regions, but predictions may be uncertain or difficult to interpret.

This project implements a 3D U-Net segmentation pipeline with uncertainty-aware analysis and explainability techniques. It presents segmentation outputs alongside uncertainty maps and Grad-CAM visualizations.

## 2. Key Features

- 3D U-Net brain tumor segmentation.
- Multi-modal MRI input: FLAIR, T1, T1ce, and T2.
- Monte Carlo Dropout uncertainty estimation using 20 forward passes.
- Predictive entropy and expected entropy analysis.
- Mutual information estimation.
- Grad-CAM explainability.
- Robustness experiments using intensity variation and Gaussian noise.
- Segmentation metrics: Dice, IoU, precision, and recall.
- Interactive Streamlit and Plotly dashboard.
- MongoDB integration for prediction metadata and history.

## 3. System Architecture

```text
Four MRI Modalities
(FLAIR, T1, T1ce, T2)
          |
          v
MRI Preprocessing
Normalization, Resizing, Padding
          |
          v
Constrained 3D U-Net
          |
          v
Tumor Segmentation
          |
          +----------------------+
          |                      |
          v                      v
Uncertainty Estimation      Grad-CAM
(MC Dropout)                Explainability
          |                      |
          +----------+-----------+
                     |
                     v
             Streamlit Dashboard
                     |
             +-------+-------+
             |               |
             v               v
         Plotly Views      MongoDB
                         Result Metadata
```

## 4. Dataset
   Experiments use the BraTS 2019 brain tumor MRI dataset.

Each patient has four MRI modalities:

- FLAIR
- T1
- T1ce
- T2
  Original segmentation labels are remapped into four model classes.

Dataset note: Raw MRI data and processed patient caches are excluded from this repository. Obtain the dataset through its authorized distribution source and follow its terms of use.

## 5. Model Details
The segmentation model is a MONAI 3D U-Net.
Parameter Configuration
Input channels 4
Output classes 4
Spatial dimensions 3D
Channels 8, 16, 32, 64
Strides 2, 2, 2
Residual units 1
Dropout 0.1
The application expects the constrained model checkpoint at:
models/brain_mask_constrained_unet.pth

Important: Model checkpoints are excluded from this repository. The required checkpoint must be obtained or placed at the expected local path before running inference.

## 6. Experimental Results
The constrained model achieved a mean validation Dice score of approximately 0.23793.

Available three-patient test experiment:
Model Mean foreground Dice
Baseline U-Net 0.0093
Constrained U-Net 0.2136
These results are preliminary. The comparison uses a very small test sample, and model configurations may differ. It should not be interpreted as a controlled clinical or statistical comparison.
Uncertainty Analysis
The project evaluates:

- Predictive entropy
- Expected entropy
- Mutual information
- Uncertainty in relation to segmentation errors
  These uncertainty estimates are model-analysis outputs, not calibrated clinical confidence scores.

## 7. Technology Stack
   Component Technology
   Programming language Python 3.11
   Deep learning PyTorch
   Medical imaging AI MONAI
   MRI file handling NiBabel
   Numerical processing NumPy, SciPy
   Interactive dashboard Streamlit
   Visualization Plotly
   Database MongoDB
   Explainability Grad-CAM
   Uncertainty estimation Monte Carlo Dropout
## 8. Project Structure
   BrainTumorSegmentation/
   |
   |-- app/
   | |-- app.py
   | |-- utils/
   | |-- model_inference.py
   | |-- explainability.py
   |
   |-- research/
   | |-- experiment_info.json
   | |-- training_history.csv
   | |-- constrained_model_test_results.csv
   | |-- constrained_model_test_results.json
   |
   |-- results/
   | |-- graphs/
   | |-- robustness/
   | |-- segmentation/
   | |-- uncertainty/
   | |-- extended_segmentation_metrics.csv
   | |-- uncertainty_error_validation.csv
   |
   |-- requirements.txt
   |-- .gitignore
   |-- README.md

Dataset files, cached MRI volumes, and trained model checkpoints are excluded from Git.

## 9. Installation and Setup
Prerequisites

- Python 3.11
- Anaconda or Miniconda
- MongoDB Community Server
- Git
  Step 1: Clone the repository
  git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
  cd YOUR_REPOSITORY

Replace the URL with your actual GitHub repository URL.
Step 2: Create the Conda environment
conda create -n brainseg python=3.11 -y
conda activate brainseg

Step 3: Install dependencies
python -m pip install -r requirements.txt

The included PyTorch version is CPU-based. For other hardware configurations, install the appropriate PyTorch build using the official PyTorch installation instructions.
Step 4: Add the model checkpoint
Place the required checkpoint at:
models/brain_mask_constrained_unet.pth

The model checkpoint is not distributed in this repository.
Step 5: Configure MongoDB
Start your local MongoDB service.

Default local connection:
mongodb://localhost:27017

Do not commit database credentials, private connection strings, or .env files.
Step 6: Run the application
From the project root:
python -m streamlit run app/app.py

Streamlit will display the local dashboard URL in the terminal.

## 10. Using the Application

1. Start the MongoDB service.
2. Start the Streamlit application.
3. Enter a patient identifier.
4. Upload the four MRI NIfTI files: FLAIR, T1, T1ce, and T2.
5. Run segmentation.
6. Inspect the predicted segmentation and visualization outputs.
7. Explore uncertainty and Grad-CAM visualizations.
8. Review saved prediction metadata in the application history.
   The application expects compatible MRI volumes belonging to the same patient and in the expected modality order.
9. Limitations

## 11. Limitations

- The inference pipeline resizes MRI volumes to 64 × 64 × 64, reducing spatial detail.
- Evaluation currently uses only three held-out test patients.
- Experiments were conducted using CPU-based computation.
- The brain-region constraint is an approximate processing method, not a validated brain-extraction system.
- Uncertainty estimates are not calibrated clinical confidence scores.
- Grad-CAM visualizations are explanatory aids, not proof of clinical correctness.
- Exported segmentation geometry requires appropriate spatial-affine and header validation.
- The model has not undergone clinical validation or external prospective evaluation.

## 12. Future Improvements

- Evaluate on a larger and independent patient cohort.
- Improve segmentation performance for underrepresented tumor classes.
- Investigate uncertainty calibration.
- Preserve original MRI spatial geometry in exported segmentation files.
- Compare additional segmentation architectures.
- Evaluate robustness across scanners and imaging protocols.
- Improve model interpretability and clinical evaluation.

## 13. Academic Project
    Project Title: Robust and Explainable Brain Tumor Segmentation Using Uncertainty-Aware Deep Learning

Project Area: Artificial Intelligence and Machine Learning

Application Domain: Medical Image Analysis

Purpose: Academic research and experimentation in deep learning-based brain tumor segmentation, uncertainty estimation, and explainability.

This repository is an academic research prototype. It is not intended for clinical diagnosis, treatment planning, or other medical decision-making.
'@ | Set-Content -Encoding UTF8 README.md


