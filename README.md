# 🏡 An Image Is Worth A Thousand Dollars
### Predicting House Prices from Exterior Visuals Using Vision Foundation Models

<p align="center">
  <img src="https://img.shields.io/badge/Research-Computer%20Vision-blueviolet?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Deep-Learning-orange?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Machine-Learning-blue?style=for-the-badge"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-Framework-EE4C2C?style=flat&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/LightGBM-Boosting-9ACD32?style=flat"/>
  <img src="https://img.shields.io/badge/Models-9-success?style=flat"/>
  <img src="https://img.shields.io/badge/Validation-Nested%20CV-informational?style=flat"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat"/>
</p>

<p align="center">
  <b>Can a photograph tell us how much a house is worth?</b>
  <br/>
  Exploring the intersection of visual intelligence, foundation models and real-world economic prediction.
</p>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Performance at a Glance](#-performance-at-a-glance)
- [Research Objectives](#-research-objectives)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Technical Methodology](#-technical-methodology)
- [Foundation Models Evaluated](#-foundation-models-evaluated)
- [Experimental Results](#-experimental-results)
- [Error Analysis](#-error-analysis)
- [Key Findings](#-key-findings)
- [Limitations and Future Directions](#-limitations-and-future-directions)
- [Technology Stack](#-technology-stack)
- [Research Team](#-research-team)
- [Acknowledgements](#-acknowledgements)

---

## 🔬 Overview

What if we could estimate the value of a property using nothing but a photograph of its exterior?

House prices are influenced by numerous factors, including location, property size, architectural style, structural condition and surrounding environments. While many of these factors are difficult to quantify visually, exterior photographs contain valuable semantic and spatial information.

This research investigates whether modern **Vision Foundation Models (VFMs)** can extract economically relevant representations from property photographs and use them to predict residential house prices.

Using the Southern California House Prices and Images dataset, we benchmarked nine pretrained vision encoders and developed a predictive pipeline integrating:

- Vision-language foundation models
- Advanced visual feature extraction
- Kernel Ridge Regression (KRR)
- Multiple Kernel Learning (MKL)
- Nested cross-validation
- Stacked ensemble learning

Rather than fine-tuning large neural networks on a relatively small dataset, we investigate the effectiveness of frozen pretrained representations combined with carefully optimised machine learning models.

**The central research question:**

*How much information about a property's market value can be extracted from a single exterior photograph?*

---

## 📊 Performance at a Glance

<p align="center">
  <img src="https://img.shields.io/badge/R²-0.661-brightgreen?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/CV%20MSE-53%2C080-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/CV%20RMSE-%24230.4K-orange?style=for-the-badge"/>
</p>

| Metric | Final Performance |
|:---|---:|
| Cross-validated R² | **0.661** |
| Cross-validated MSE | **53,080** |
| Cross-validated RMSE | **230.4K** |
| Public Kaggle MSE | **49,419** |
| Pretrained encoders evaluated | **9** |
| Out-of-fold models combined | **48** |
| Improvement over mean baseline | **66.1% lower MSE** |

The final ensemble substantially outperformed the mean-prediction baseline, demonstrating the predictive potential of visual representations learned by modern foundation models.

---

## 🎯 Research Objectives

The project was designed around five primary objectives:

1. **Foundation Model Benchmarking:** Investigate how different pretrained vision encoders represent property characteristics and visual semantics.

2. **Feature Representation:** Explore global embeddings, patch-level information and spatially pooled visual descriptors.

3. **Non-linear Prediction:** Evaluate whether kernel-based approaches can capture complex relationships between visual features and property prices.

4. **Model Combination:** Investigate Multiple Kernel Learning and ensemble methods to improve predictive performance.

5. **Generalisation Analysis:** Use cross-validation, ablation experiments and error analysis to understand model strengths and limitations.

---

## 🏘️ Dataset

**SoCal House Prices and Images**

The experiments use exterior property photographs from the Southern California housing dataset.

| Dataset Component | Quantity |
|:---|---:|
| Training images | 8,000 |
| Test images | 3,000 |
| Geographic coverage | Southern California |
| Input modality | Exterior photographs |
| Prediction target | House sale price |

**Dataset source:** [Kaggle – House Prices and Images](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal)

The model relies on exterior visual information rather than explicitly supplied property attributes such as square footage or geographical coordinates.

---

## 🧩 Model Architecture

The proposed framework combines complementary visual representations with multiple predictive models.

```mermaid
flowchart TD
    A["🏡 Exterior Property Images"] --> B["Pretrained Vision Foundation Models"]

    B --> C["Global Embeddings"]
    B --> D["Patch-Level Features"]
    B --> E["Spatial 2×2 Grid Features"]

    C --> F["Feature Processing"]
    D --> F
    E --> F

    F --> G["Standardisation · Winsorisation · PCA"]

    G --> H["Predictive Models"]

    H --> I["Ridge Regression"]
    H --> J["Kernel Ridge Regression"]
    H --> K["Multiple Kernel Learning"]
    H --> L["MLP and LightGBM"]

    I --> M["48 Out-of-Fold Predictions"]
    J --> M
    K --> M
    L --> M

    M --> N["Nested Cross-Validation"]
    N --> O["Stacked Ensemble"]
    O --> P["💰 House Price Prediction"]
```

The architecture was designed to capture different aspects of visual information while reducing dependence on any single feature representation.

---

## 🧠 Technical Methodology

### 1. Vision Foundation Model Benchmarking

Nine pretrained vision encoders were evaluated to investigate their effectiveness in extracting meaningful representations from exterior property photographs.

The models included:

- OpenAI CLIP
- SigLIP
- SigLIP2
- EVA02-CLIP
- DFN-5B CLIP
- PE-Core
- DINOv2-L at 224px
- DINOv2-L at 448px
- ConvNeXt-B

### 2. Multi-Level Feature Extraction

Three complementary visual representations were explored:

| Representation | Purpose |
|:---|:---|
| CLS / Attention-Pooled Token | Global semantic representation |
| Mean-Pooled Patch Tokens | Information across the entire image |
| 2×2 Spatial Grid | Coarse spatial and structural information |

Additional experiments explored hand-crafted visual statistics and CLIP zero-shot attribute representations.

### 3. Feature Engineering and Processing

The extracted features underwent several preprocessing stages:

- Feature standardisation
- Winsorisation to reduce extreme values
- PCA dimensionality reduction
- Feature block scaling
- Image mirroring and augmentation

These operations were performed within the training folds to avoid information leakage.

### 4. Kernel-Based Regression

Gaussian Radial Basis Function (RBF) Kernel Ridge Regression was used to model non-linear relationships between visual embeddings and property prices.

Exact Leave-One-Out cross-validation was used to efficiently select kernel hyperparameters.

### 5. Multiple Kernel Learning

Multiple Kernel Learning was introduced to combine different feature blocks while learning their relative contributions.

This allowed stronger visual encoders to contribute more effectively instead of treating every representation equally.

### 6. Ensemble Learning and Stacking

A two-level ensemble architecture combined 48 out-of-fold prediction vectors.

The final stacking framework explored:

- Convex prediction blending
- LightGBM-based stacking
- Comparable-property similarity features
- Perceptual hash-based duplicate features
- Nested cross-validation for model selection

---

## 🏆 Foundation Models Evaluated

The experiments demonstrated substantial differences between pretrained visual representations.

| Vision Encoder | Ridge MSE | MKL Weight |
|:---|---:|---:|
| PE-Core-L/14 | 61,799 | 2.0 |
| DFN-5B CLIP | 62,826 | 1.5 |
| EVA02-CLIP-L/14 | 64,464 | 0.8 |
| SigLIP So400m | 65,631 | 0.5 |
| SigLIP2 So400m | 69,696 | 0.0 |
| OpenAI CLIP L/14 | 77,864 | 0.0 |
| DINOv2-L/14 @448 | 82,754 | 0.2 |
| DINOv2-L/14 @224 | 84,815 | 0.0 |
| ConvNeXt-B | 101,023 | 0.0 |

*Values are the reported five-fold cross-validation results. The MKL weights are learned feature-block weights, not probabilities.*

The results highlight the importance of semantic representations learned through image-text pretraining.

---

## 📈 Experimental Results

The final modelling experiments compared several predictive approaches.

| Model | MSE | R² |
|:---|---:|---:|
| Mean Predictor | 156,688 | 0.000 |
| Fine-tuned CLIP ViT-L/14 | 74,929 | 0.522 |
| PE-Core-L Ridge | 61,799 | 0.606 |
| All Encoders + MLP | 59,350 | 0.621 |
| All Encoders + Ridge | 57,088 | 0.636 |
| All Encoders + RBF-KRR | 55,887 | 0.643 |
| Image-Text Encoders + RBF-KRR | 55,035 | 0.649 |
| All Encoders + MKL-KRR | 54,014 | 0.655 |
| **Final Stacked Ensemble** | **53,080** | **0.661** |

The final ensemble achieved the strongest cross-validated performance among the evaluated approaches.

---

## 🔍 Error Analysis

Beyond overall predictive performance, we investigated where the model struggled and why.

**Overprediction**

Some ordinary properties were substantially overvalued because their photographs featured:

- Professional staging
- Twilight photography
- Illuminated windows
- Sunset skies
- Well-maintained gardens

These patterns suggest that visual presentation and perceived luxury can influence the model's predictions.

**Underprediction**

Some high-value properties were significantly undervalued, particularly:

- Rural and semi-rural estates
- Large land-intensive properties
- Horse properties
- Properties with substantial surrounding land

Their market value depends heavily on land characteristics and geographical context, which cannot be reliably determined from a single exterior photograph.

---

## 💡 Key Research Findings

The experiments produced several important observations:

- Image-text contrastive encoders outperformed ImageNet-supervised and self-supervised alternatives.
- Kernel Ridge Regression consistently improved over linear regression.
- Multiple Kernel Learning outperformed equal-weight kernel combinations.
- Spatial patch representations provided additional information beyond global embeddings.
- Fine-tuning pretrained networks performed worse than frozen feature extraction in this experimental setting.
- Ensemble stacking delivered additional predictive improvements.
- Image-only valuation remains limited by information that is not visible in exterior photographs.

---

## 🚧 Limitations and Future Directions

Although the results demonstrate the potential of visual house price prediction, several limitations remain.

**Current limitations**

- A single exterior photograph cannot capture complete property characteristics.
- Geographical location and land size remain difficult to infer accurately.
- High-value and visually atypical properties are harder to predict.
- Image quality and professional staging can introduce visual biases.

**Potential future improvements**

- Incorporating multiple exterior and interior photographs.
- Integrating geographical and neighbourhood-level information.
- Exploring parameter-efficient foundation model adaptation.
- Investigating uncertainty-aware quantile regression.
- Improving predictions for rural and high-value properties.
- Exploring higher-resolution visual representations.

---

## 🛠️ Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,pytorch" />
</p>

**Core technologies and methods**

| Area | Tools and Techniques |
|:---|:---|
| Programming | Python |
| Deep Learning | PyTorch |
| Computer Vision | CLIP, SigLIP, DINOv2, EVA-CLIP, PE-Core |
| Machine Learning | Scikit-learn, LightGBM |
| Feature Engineering | PCA, Visual Embeddings, Feature Scaling |
| Regression | Ridge Regression, Kernel Ridge Regression |
| Kernel Learning | Gaussian RBF, Multiple Kernel Learning |
| Ensemble Learning | Convex Blending, Stacked Generalisation |
| Evaluation | Nested CV, Exact LOO, MSE, RMSE, R² |

---

## 👥 Research Team

**Om Subrato Dey**  
University of Melbourne

**Anushka**  
University of Melbourne

Collaborative research project investigating the application of vision foundation models to real-world predictive modelling.

---

## 🎓 Academic Context

Developed at **The University of Melbourne** as a collaborative research project on computer vision and machine learning.

**Research Title:** An Image Is Worth A Thousand Dollars: Predict House Prices from Exterior Visuals Using Vision Foundation Models.

---

## 📄 References

The research builds upon pretrained vision architectures, kernel learning and ensemble modelling methods, including:

- CLIP – Learning Transferable Visual Models From Natural Language Supervision.
- DINOv2 – Learning Robust Visual Features Without Supervision.
- SigLIP – Sigmoid Loss for Language Image Pre-Training.
- LightGBM – A Highly Efficient Gradient Boosting Decision Tree.
- Stacked Generalization – David H. Wolpert.

For the complete bibliography, refer to the accompanying research paper.

---

## 📜 License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>Building intelligent systems that turn visual information into meaningful predictions.</b>
  <br/>
  <sub>Computer Vision • Foundation Models • Machine Learning • Research</sub>
</p>
