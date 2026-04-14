# OCT Tissue Classification Starter

This repository contains a PyTorch-based pipeline for OCT (Optical Coherence Tomography) biomedical image classification.

The goal is to build a clean and reusable workflow for:
- loading OCT images
- training a deep learning classifier
- evaluating performance
- adapting the pipeline later to tissue characterization tasks in laser osteotomy or bone-ablation imaging workflows

---

## Dataset

We use the OCTMNIST dataset from MedMNIST, which contains retinal OCT images categorized into four classes:
- Choroidal Neovascularization (CNV)
- Diabetic Macular Edema (DME)
- Drusen
- Normal

---

## Model

We use a ResNet18 architecture with transfer learning.

The model is initialized with pretrained weights from ImageNet and the final classification layer is adapted to the OCT dataset.

This approach allows:
- faster convergence
- improved performance on limited biomedical data
- efficient use of computational resources

---

## Training Setup

- Batch size: 16  
- Epochs: 2  
- Optimizer: Adam  
- Loss function: CrossEntropyLoss  
- Image size: 224 × 224  

---

## Results

A short training run produced:

- **Training Accuracy:** 90.7%  
- **Validation Accuracy:** 91.4%  

Loss and accuracy curves are saved in `results/plots/`.

---

## Project Structure

- `src/` : model, training, evaluation code  
- `results/` : saved plots and trained models  
- `notebooks/` : optional experiments  
- `data/` : local data storage (not tracked in Git)  

---

## Setup

```bash
python3 -m virtualenv venv
source venv/bin/activate
pip install -r requirements.txt


## Evaluation

The trained model was evaluated on the test set.

### Classification Report (Test Set)

- Overall Accuracy: **80%**

| Class | Precision | Recall | F1-score |
|------|----------|--------|---------|
| CNV | 0.72 | 0.96 | 0.82 |
| DME | 0.94 | 0.96 | 0.95 |
| Drusen | 0.96 | 0.32 | 0.48 |
| Normal | 0.74 | 0.96 | 0.84 |

The confusion matrix is available in: results/plots/confusion_matrix.png
