# Detector of AI-generated satellite images

Code for the master's thesis *Desenvolupament d'un detector d'imatges de satèl·lit generades per intel·ligència artificial* (MSc in Cybersecurity, UOC).

The detector separates real satellite tiles from tiles generated with CycleGAN, using the *Deep fake geography* dataset (Zhao et al., 2021). Each image is reduced to 17 spectral descriptors of its noise residual. An autoencoder trained only on real images adds its reconstruction error. A gradient boosting classifier then decides.

## Method

```
image ──► RGB 8 bits ──► grey ──► noise residual R = I − median3x3(I) ──► FFT
                                                                          │
      17 descriptors:  9 local peaks at (u,v) multiples of 64 (N/2, N/4)  │
                       periodic peak, Nyquist peak                        │
                       6 radial power descriptors                         ◄┘
          │
          ▼  quantile normalisation (fitted on training data)
   autoencoder (real images only, Optuna TPE) ──► ln(reconstruction error)
          │
          ▼  17 + 1 variables
   HistGradientBoosting (300 trees, lr 0.08, balanced) ──► score > τ  ⇒  generated
   τ = 95th percentile of the scores of the validation real images (target FPR 5 %)
```

**Validation.**
- StratifiedGroupKFold(5) on spatial blocks of 4×4 tiles, repeated twice (10 partitions). A real Tacoma tile and its two generated versions always fall in the same block.
- Inside each training partition, 20 % of the blocks are held out as validation; τ is fixed on them.
- Differences between models are tested with the Nadeau–Bengio corrected t-test.

**Scenarios.**
- **1:** both generated styles in training and test.
- **S→B:** train on the Seattle style, test on the Beijing style.
- **B→S:** the reverse.

**Configurations compared.**
- **LB:** Nyquist peak alone.
- **AE:** reconstruction error alone.
- **RL** and **RL+AE:** logistic regression, without and with the AE error.
- **GB** and **GB+AE:** gradient boosting, without and with the AE error.

## Repository

| File | What it does |
|---|---|
| `src/data.py` | Dataset index and spatial blocks |
| `src/features.py` | 56 EDA descriptors, 17 spectral descriptors, 14 perturbations |
| `src/model.py` | Autoencoder, Optuna search, out-of-fold error, LR/GB, Nadeau–Bengio test |
| `01_eda.py` | Data quality (true format, channels, size, pairing), AUC of each of the 56 descriptors, LR/GB per family |
| `02_features.py` | 17 spectral descriptors of every image, clean and under 14 perturbations |
| `03_detector.py` | 10-partition evaluation: 6 configurations × 3 scenarios, tests, hyperparameters, permutation importance, robustness of GB+AE |
| `04_augmentation.py` | Preliminary test: RL+AE trained with perturbed images |

## Usage

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python 01_eda.py --data path/to/data
python 02_features.py --data path/to/data
python 03_detector.py
python 04_augmentation.py
```

`path/to/data` is the `data` folder of the dataset, with this structure:

```
data/
├── authentic/Tacoma/      2016 real tiles (RGBA PNG)
├── authentic/Seattle/     1008 real tiles
├── authentic/Beijing/     1008 real tiles
├── fake/Seattle_style/    2016 generated tiles (.jpg extension, PNG content)
└── fake/Beijing_style/    2016 generated tiles
```

Results are written as CSV and JSON files to `results/`. `03_detector.py` prints the tables of the thesis: AUC / TPR (%) / FPR (%) by scenario and configuration, the p-values, and the robustness of GB+AE.

All runs use the CPU only. Reference machine: Intel i9-11950H, 32 GB RAM, Windows 11, Python 3.9.13. Approximate times on that machine:
- `01_eda.py`: about 5 min
- `02_features.py`: about 7 min
- `03_detector.py`: about 15 min
- `04_augmentation.py`: about 6 min

## Perturbations

The detector is trained on clean images only. The test images are then perturbed and scored with the same τ.

| Type | Variants |
|---|---|
| JPEG compression | quality 95, 85, 75, 50 |
| Gaussian blur | σ = 0.5, 1 px |
| Gaussian noise | σ = 2, 5 grey levels |
| Rescaling | ×1.5, ×0.75, ×0.5 (bicubic), back to 256×256 |
| Crop | random 224×224 crop, resized to 256×256 by the perturbation, or kept at 224×224 and resized by the detector |
| Combination | reduced to 192×192 + JPEG quality 85 |

## Data

Zhao, B., Zhang, S., Xu, C., Sun, Y., & Deng, C. (2021). Deep fake geography? When geospatial data encounter Artificial Intelligence. *Cartography and Geographic Information Science*, 48(4), 338–352. https://doi.org/10.1080/15230406.2021.1910075

The images are not included in this repository. Download them from the source given by the authors.
