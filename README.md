# OCT Tissue Classification Starter

This repository contains a PyTorch starter pipeline for OCT-based biomedical image classification.

The goal is to build a clean and reusable workflow for:
- loading OCT images
- training a deep learning classifier
- evaluating performance
- adapting the pipeline later to tissue characterization tasks in laser osteotomy or bone-ablation imaging workflows

## Structure

- `src/` : model, training, evaluation code
- `results/` : saved plots and trained models
- `notebooks/` : optional experiments
- `data/` : local data storage (not tracked in Git)

## Setup

```bash
python3 -m virtualenv venv
source venv/bin/activate
pip install -r requirements.txt
