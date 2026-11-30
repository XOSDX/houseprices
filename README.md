# 🏡 An Image Is Worth A Thousand Dollars
### Predicting House Prices from Exterior Visuals Using Vision Foundation Models

<p align="center">
  <b>Computer Vision · Deep Learning · Machine Learning · Predictive Modelling</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Computer-Vision-purple" />
  <img src="https://img.shields.io/badge/Models-9-green" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" />
</p>

---

## 📌 Overview

Can a photograph tell us how much a house is worth?

This research project investigates the potential of **pretrained vision foundation models** to predict residential property prices using exterior photographs alone.

Using 8,000 Southern California property images, we benchmarked nine pretrained vision encoders and developed a machine learning pipeline combining advanced feature extraction, Kernel Ridge Regression, Multiple Kernel Learning, and ensemble stacking.

The objective was to investigate how effectively visual representations capture economically relevant information such as architectural style, property condition, landscaping, and surrounding environments.

## 🎯 Key Results

| Evaluation Metric | Performance |
|---|---:|
| Cross-validated R² | **0.661** |
| Cross-validated MSE | **53,080** |
| Cross-validated RMSE | **$230.4K** |
| Public Kaggle MSE | **49,419** |
| Vision encoders evaluated | **9** |
| Out-of-fold models stacked | **48** |
| Improvement over mean baseline | **66.1%** |

> 🚀 The final ensemble achieved an R² of 0.661, explaining approximately 66.1% of the variation in house prices through exterior visual information.

## 🧠 Technical Approach

The project follows a multi-stage machine learning pipeline:

**1. Vision Foundation Models**

Benchmarked nine pretrained visual encoders:

- OpenAI CLIP
- SigLIP
- SigLIP2
- EVA-CLIP
- DFN-5B CLIP
- PE-Core
- DINOv2 (224px and 448px)
- ConvNeXt-B

**2. Feature Extraction**

Extracted complementary visual representations using:

- CLS / attention-pooled embeddings
- Mean-pooled patch tokens
- Spatial 2×2 grid representations
- Hand-crafted visual statistics
- CLIP zero-shot attribute scores

**3. Feature Processing**

Applied:

- Feature standardisation
- Winsorisation
- PCA dimensionality reduction
- Feature block scaling
- Image mirroring and augmentation

**4. Predictive Modelling**

Experimented with multiple approaches:

- Ridge Regression
- Gaussian RBF Kernel Ridge Regression
- Multiple Kernel Learning (MKL)
- Cosine Similarity k-Nearest Neighbours
- Multi-Layer Perceptron (MLP)
- LightGBM

**5. Ensemble Learning**

Developed a stacked ensemble combining 48 out-of-fold prediction vectors through convex blending and LightGBM, with nested cross-validation for model selection.

## 📊 Experimental Findings

Some of the most important findings include:

- Image-text contrastive encoders consistently outperformed ImageNet-supervised and self-supervised alternatives.
- Kernel Ridge Regression improved performance over linear regression.
- Multiple Kernel Learning outperformed equal-weight kernel combinations.
- Spatial patch representations captured useful information lost through global pooling.
- Fine-tuning pretrained networks performed worse than keeping the foundation models frozen.
- Ensemble stacking further improved predictive performance.

## 🔍 Error Analysis

The study also investigated where image-based predictions fail.

**Overprediction:** Professionally staged photographs, illuminated facades, sunset lighting, and polished landscaping sometimes caused ordinary properties to receive inflated predictions.

**Underprediction:** Rural properties, large estates, horse properties, and land-intensive homes were frequently undervalued because their actual worth depends on land size and location, which cannot be reliably inferred from a single exterior photograph.

These findings highlight the limitations of relying exclusively on visual information for real estate valuation.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Vision Models | CLIP, SigLIP, DINOv2, EVA-CLIP, PE-Core |
| Machine Learning | Scikit-learn, LightGBM |
| Feature Engineering | PCA, Embeddings, Visual Descriptors |
| Modelling | KRR, MKL, Ridge Regression, MLP |
| Evaluation | Nested Cross-Validation, LOO, MSE, RMSE, R² |

## 📁 Dataset

The experiments use the **SoCal House Prices and Images Dataset**.

- 8,000 training images
- 3,000 test images
- Southern California residential properties

Dataset: [House Prices and Images – Kaggle](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal)

## 🔬 Research & Methodology

The research explores the relationship between visual representations and property valuation, with particular emphasis on:

- Foundation model benchmarking
- Non-linear regression
- Multiple kernel learning
- Out-of-fold prediction
- Nested cross-validation
- Model interpretability and error analysis

The complete methodology and experimental results are documented in the accompanying research report.

## ⚠️ Limitations & Future Work

Although exterior photographs provide valuable predictive information, they cannot capture every factor influencing property prices.

Potential improvements include:

- Incorporating interior and multiple exterior photographs.
- Integrating geographical and neighbourhood information.
- Exploring parameter-efficient foundation model adaptation.
- Developing quantile regression for uncertainty-aware predictions.
- Improving predictions for rural and high-value properties.

## 👥 Contributors

**Om Subrato Dey**  
University of Melbourne

**Anushka**  
University of Melbourne

## 🎓 Academic Context

Developed as a collaborative research project at **The University of Melbourne**, exploring the application of modern vision foundation models to real-world predictive modelling.

## 📜 License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>Exploring the intersection of Computer Vision, Foundation Models and Real-World Machine Learning.</b>
</p>
