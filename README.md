<div align="center">

# An Image Is Worth A Thousand Dollars

### Predict House Prices from Exterior Visuals using Vision Foundation Models

**Anushka · Om Subrato Dey**  
The University of Melbourne | COMP90086 Computer Vision

![Research](https://img.shields.io/badge/Research-Computer%20Vision-4338ca?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

[Results](#results) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Run the notebook](#reproduce-the-experiments) · [Limitations](#limitations)

*How much of a home's sale price can be inferred from a single exterior photograph?*

</div>

---

## Results

<div align="center">
<table>
<tr><td align="center" width="33%"><h2>0.661</h2>Reported R²</td><td align="center" width="33%"><h2>66.1%</h2>MSE reduction vs. mean baseline</td><td align="center" width="33%"><h2>49,419</h2>Public Kaggle MSE</td></tr>
<tr><td align="center"><h2>$230.4K</h2>CV RMSE</td><td align="center"><h2>$159.4K</h2>CV MAE</td><td align="center"><h2>53,080</h2>Final CV MSE</td></tr>
</table>
<img src="figures/pred_vs_true.png" width="70%" alt="Predicted versus actual prices for 8,000 out-of-fold predictions"/>
<p><sub>Out-of-fold predictions: regression toward the mean is particularly visible for high-priced homes.</sub></p>
</div>

The task is image-only regression on 8,000 labelled Southern California listing photographs and 3,000 held-out test photographs. No structured property attributes or exact coordinates are supplied. We compare nine frozen pretrained encoder configurations, optimise non-linear read-outs and combine 48 candidate prediction vectors. The strongest reported configuration averages a calibrated convex blend and a LightGBM stacker.

> [!NOTE]
> Prices are expressed in thousands of US dollars (USD 1,000). MSE is in squared thousands of USD; RMSE and MAE are in thousands of USD. The public leaderboard score uses only its public test subset and is not a directly comparable validation estimate. All reported scores are historical results, not a fresh execution of the public notebook.

## Architecture

```mermaid
flowchart TD
    A["Single exterior photo"] --> B["Whole-image resize + horizontal flip"]
    B --> C["9 frozen vision encoder configurations"]
    C --> D["CLS or attention pool / mean patches / 2×2 spatial pool"]
    B --> E["80 handcrafted descriptors + 69 zero-shot scores"]
    D --> F["Fold-safe scaling, winsorisation and optional PCA"]
    E --> F
    F --> G["45 level-1 configurations: ridge, RBF-KRR, MKL, kNN, MLP, LightGBM"]
    B --> H["3 fine-tuned network configurations"]
    G --> I["48 OOF prediction vectors"]
    H --> I
    C --> J["Nearest-neighbour comparable-price features"]
    B --> K["Perceptual-hash duplicate features"]
    I --> L["Calibrated convex blend"]
    I --> M["LightGBM stacker"]
    J --> M
    K --> M
    L --> N["50/50 average"]
    M --> N
    N --> O["House price estimate"]
    classDef input fill:#172554,color:#fff,stroke:#60a5fa;
    classDef enc fill:#312e81,color:#fff,stroke:#818cf8;
    classDef stack fill:#164e63,color:#fff,stroke:#22d3ee;
    classDef output fill:#14532d,color:#fff,stroke:#4ade80;
    class A,B input;
    class C,D,E,F,G,H enc;
    class I,J,K,L,M,N stack;
    class O output;
```

## Benchmarks

### Encoder comparison

Five-fold CV, as reported in Table I. Ridge uses global, mean-patch and spatial features; RBF-KRR uses PCA-512 and a square-root target. A dash denotes a result not reported. MKL weights are not probabilities.

| Encoder | Ridge MSE ↓ | RBF-KRR MSE ↓ | MKL weight |
|:--|--:|--:|--:|
| PE-Core-L/14 @336 | **61,799** | **56,087** | 2.0 |
| DFN-5B CLIP H/14 @378 | 62,826 | 59,217 | 1.5 |
| EVA02-CLIP-L/14 @336 | 64,464 | 59,378 | 0.8 |
| SigLIP So400m @384 | 65,631 | 59,796 | 0.5 |
| SigLIP2 So400m @384 | 69,696 | 63,497 | 0.0 |
| OpenAI CLIP L/14 @336 | 77,864 | 72,388 | 0.0 |
| DINOv2-L/14 @448 | 82,754 | — | 0.2 |
| DINOv2-L/14 @224 | 84,815 | — | 0.0 |
| ConvNeXt-B IN-22k @224 | 101,023 | — | 0.0 |

### Model comparison

| Method | MSE ↓ | RMSE (USD 1,000) ↓ | R² ↑ |
|:--|--:|--:|--:|
| Training-fold mean | 156,688 | 395.8 | 0.000 |
| Handcrafted statistics + LightGBM | 137,397 | 370.7 | 0.123 |
| Best fine-tuned CLIP ViT-L/14 | 74,929 | 273.7 | 0.522 |
| PE-Core-L + Ridge | 61,799 | 248.6 | 0.606 |
| All encoders + LightGBM (PCA-32) | 61,302 | 247.6 | 0.609 |
| All encoders + MLP | 59,350 | 243.6 | 0.621 |
| All encoders + Ridge | 57,088 | 238.9 | 0.636 |
| PE-Core-L + RBF-KRR | 56,087 | 236.8 | 0.642 |
| All encoders + RBF-KRR | 55,887 | 236.4 | 0.643 |
| Image-text encoders + RBF-KRR | 55,035 | 234.6 | 0.649 |
| All encoders + MKL-KRR | 54,014 | 232.4 | 0.655 |
| **Convex + LightGBM stack** | **53,080** | **230.4** | **0.661** |
| Kaggle public leaderboard | 49,419 | 222.3 | — |

The baseline-relative MSE reduction is 66.1%; the final ensemble improves on MKL-KRR by about 1.7%. The final fold MSE standard deviation is 2,687.3; close stacker scores should be treated as effectively tied rather than statistically significant gains. The report rounds the baseline R² to zero; the fold-specific mean predictor need not have exactly zero pooled R².

[Full original model-comparison figure](figures/model_comparison.png) · [Machine-readable benchmark tables](results/)

<details>
<summary><b>Technical methodology and mathematical formulation</b></summary>

### Frozen representations

Whole-image resizing preserves context lost during centre cropping. Original and mirrored embeddings are averaged. Global pooled tokens, mean patch tokens and a 2×2 spatial grid capture semantic and layout information. Auxiliary blocks contain 80 handcrafted statistics and 69 CLIP zero-shot scores; both receive zero weight in the reported MKL fit.

### Regression and kernel learning

Feature preprocessing is fitted within training folds: standardisation, winsorisation at ±8 standard deviations, optional PCA and unit total variance per block. Raw, square-root and log targets are evaluated; predictions are inverted to raw price units for scoring.

$$
K_{ij}=\exp(-\gamma\|x_i-x_j\|^2),\qquad \hat f(x)=k(x)^\top(K+\alpha I)^{-1}z
$$

An eigendecomposition permits exact leave-one-out residuals for 25 regularisation values per kernel width. The MKL implementation uses a weighted distance inside the Gaussian kernel (not a simple weighted sum of kernel matrices):

$$
k_w(x,x')=\exp\left(-\frac{\sum_b w_b\|x_b-x'_b\|^2/m_b}{\sum_b w_b}\right)
$$

Here $m_b$ is the median squared distance for block $b$. The study uses coordinate descent on a training-fold subset to select block weights.

### Level-2 stacking

Five price-decile-stratified folds (seed 42) produce out-of-fold predictions for 45 frozen-feature configurations and three fine-tuned configurations. The final stack averages a convex blend with linear calibration and a shallow LightGBM model with comparable-price and perceptual-hash meta-features. Frozen-feature test predictions average the five-fold ensemble and a full-data refit with equal weight for each of those two components.

**Validation scope:** The notebook cross-validates the second-level stackers on one precomputed OOF matrix and selects the lowest-scoring candidate on those same folds. Level-1 OOF rows used to train the stacker may depend on labels in its held-out fold. This is not a fully independent, end-to-end nested CV estimate; stricter evaluation would regenerate all level-1 predictions and meta-features within every outer training split and evaluate the selected pipeline on an untouched outer split. The reported results are retained as originally measured.

</details>

## What the experiments reveal

| Experiment | Finding |
|:--|:--|
| Representation | Adding mean patches and spatial pooling improved DINOv2-L Ridge MSE by 6.5% vs. CLS alone. |
| Image framing | Whole-image resizing improved MSE by 3.4% vs. centre crop in the DINOv2-L ablation. |
| Target transform | Square-root price performed best among the investigated transforms in the reported experiments. |
| Transfer learning | All six image-text encoders beat the evaluated self-supervised and ImageNet-trained encoders on the Ridge comparison. |
| Fine-tuning | Tested end-to-end fine-tuning underperformed the frozen-feature pipeline on this dataset and budget. |

<div align="center">
<img src="figures/learning_curve.png" width="46%" alt="CLIP Ridge learning curve"/>
<img src="figures/ft_curves.png" width="46%" alt="Held-out fold error across fine-tuning epochs"/>
<p><sub>Original notebook plots: learning curve (left) and fine-tuning curves (right).</sub></p>
</div>

## Error analysis

<div align="center">
<img src="figures/error_by_decile.png" width="95%" alt="Prediction bias and share of squared error by true-price decile"/>
</div>

**45.2% of squared error** comes from the highest-price decile ($1.3M–$2M). Its average signed error is −$385.9K, whereas the cheapest decile is overpredicted by $89.2K on average. Polished photographs can suggest luxury even for ordinary homes; rural estates may be undervalued because land and location are not reliably visible.

<div align="center"><img src="figures/novelty_error.png" width="65%" alt="MSE is higher for visually unusual properties"/></div>

The report's Figure 4 also examines DINOv2 linear-probe patch contributions as a proxy for representation behaviour, not explanations of the final non-linear ensemble. Property-image galleries are not bundled with this public copy.

## Reproduce the experiments

### Dataset and environment

[COMP90086 competition](https://www.kaggle.com/competitions/comp-90086-2026) · [Original SoCal dataset](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal)

Use the competition-formatted archive (the original dataset page is background, not necessarily a drop-in substitute). Access and redistribution are subject to dataset and course rules. Dataset and pretrained weights are not included.

```text
data/
├── train.csv             # imageid, price (USD 1,000)
├── test.csv              # imageid
├── sample_solution.csv   # optional format check
├── train/                # 1.jpg ... 8000.jpg
└── test/                 # 8001.jpg ... 11000.jpg
```

The recorded run used Google Colab, one NVIDIA L4 (22 GB as reported), Python 3.13.15 and PyTorch 2.11.0+cu130. These are observed versions, not a complete environment lockfile. Internet access is required to fetch pretrained weights. GPU memory and package compatibility affect availability.

### Option A — Google Colab

1. Open [COMP90086_Final_Code.ipynb](COMP90086_Final_Code.ipynb) in Colab using its upload feature.
2. Select a GPU runtime and place the competition archive or extracted files in `MyDrive/COMP90086/data/`.
3. Review the configuration cell, grant Drive access and run all cells. To match the reported architecture set, explicitly configure the lists below instead of relying on hardware-dependent `auto`.

```python
BACKBONE_LIST = [
    "clip_l14_336", "siglip_so400m", "eva02_l", "dinov2_l",
    "dinov2_l_448", "convnext_b", "dfn5b_h14_378", "pe_core_l",
    "siglip2_so400m",
]
FINETUNE_LIST = ["ft_clip_b16", "ft_convnext_clip", "ft_clip_l14"]
N_FOLDS = 5
```

### Option B — Local Jupyter (untested on a fresh environment)

From the repository root, install a PyTorch build compatible with your platform and CUDA setup, then:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open the notebook, place the extracted dataset in `data/`, and run sequentially. A compatible GPU is recommended for the full experiments. The dependencies are an install guide, not exact historical pins.

### Synthetic smoke-test mode

Set `SMOKE = True` in the configuration cell before running all cells. The notebook includes a synthetic-data path with 240 train and 60 test images and tiny stand-in networks. It checks pipeline behaviour rather than reproducing published benchmark scores. This mode has not been re-executed in this repository audit.

### Generated outputs

```text
work/
├── features/     # cached embeddings
├── oof/          # level-1 OOF predictions
├── test/         # test predictions
├── results/      # fold IDs, stack results, submission
├── figures/      # generated plots
├── tables/       # LaTeX tables
└── cache/        # intermediate cache
```

Keep caches separate across dataset/configuration changes. Clear stale caches or use the force flags when appropriate. `KAGGLE_SUBMIT` is disabled by default; never commit Kaggle credentials.

## Repository contents

| Path | Purpose |
|:--|:--|
| `COMP90086_Final_Code.ipynb` | Cleaned notebook with original modelling logic and cleared outputs |
| `figures/` | Six aggregate plots extracted from the supplied notebook's saved outputs |
| `results/` | Transcribed benchmark CSVs from the report |
| `requirements.txt` | Dependency guide |
| `CITATION.cff` | GitHub citation metadata |
| `.gitignore` | Excludes credentials, datasets and generated artifacts |
| `AUDIT.md` | Review findings and changes |

## Limitations

Image-only predictions are not professional appraisals. Location, land area, interior features and market conditions may not be visible. Listing-photo quality and socioeconomic cues can introduce bias; fairness and cross-region generalisation have not been established. Future work includes multimodal inputs, parameter-efficient adaptation, uncertainty-aware regression, grouped validation for near-duplicate listings, and stricter end-to-end nested validation.

## Authors and citation

Anushka and Om Subrato Dey — The University of Melbourne, COMP90086 Computer Vision.

Use GitHub's **Cite this repository** feature (see [CITATION.cff](CITATION.cff)). This is an academic project report, not a claim of peer-reviewed publication.

Selected research foundations: [CLIP](https://arxiv.org/abs/2103.00020), [SigLIP](https://arxiv.org/abs/2303.15343), [DINOv2](https://arxiv.org/abs/2304.07193), [Perception Encoder](https://arxiv.org/abs/2504.13181).

> Publication and licensing: confirm the course's public-release policy and both authors' consent before uploading code or the report. Third-party data and model weights remain subject to their own terms. No new license is asserted by this README.

---

<div align="center"><sub>COMP90086 · Computer Vision · The University of Melbourne</sub></div>
