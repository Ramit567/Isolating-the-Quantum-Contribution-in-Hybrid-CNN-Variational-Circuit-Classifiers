# Does the quantum circuit help? Hybrid quantum–classical classifiers for brain tumour MRI

Code for the paper *[paper title — to be confirmed]* by Shahriar Sultan Ramit, AKM Kamrul Islam,
Md Mahmudul Hasan, Sheak Rashed Haider Noori, Masud Rana Rashel and Md Sadekur Rahaman.

This repository contains the six Kaggle notebooks that produce every number, table and figure in
the paper. They test whether a variational quantum circuit, placed on compressed CNN features,
improves three-class brain tumour classification (meningioma, glioma, pituitary tumour) over
classical models given **exactly the same inputs**, under **patient-level** cross-validation.

## Main result

| Model (patient-level 5-fold CV) | Inputs | Trainable params | Accuracy (%) |
|---|---|---|---|
| CNN head, DenseNet121 (all features) | 1,024 | 3,075 | 90.1 ± 2.0 |
| RBF-SVM | 8 | 7,983 | 86.4 ± 3.1 |
| **Hybrid VQC** (angle encoding + RealAmplitudes, L = 4, 8 qubits) | 8 | 67 | **85.3 ± 2.7** |
| Random forest | 8 | 160,876 (tree nodes) | 85.3 ± 3.7 |
| Logistic regression | 8 | 27 | 85.3 ± 3.1 |
| Linear readout, quantum circuit removed (same training loop) | 8 | 27 | 84.1 ± 3.4 |

Mean ± sd over 5 folds × 5 seeds (CNN head: 5 folds × 1 run). The hybrid is statistically
indistinguishable from every classical model on the same eight features (McNemar, Holm-corrected
p ≥ 0.41) and 4.6 points below the full-feature DenseNet121 head (p < 0.001). Splitting by slice
instead of by patient inflates accuracy by up to 5.7 points, most for high-capacity models.

## Pipeline

```
Figshare MRI slices (3,064 slices, 233 patients)
  └─ Round 1  patient-level folds (official cvind.mat) + image-level split for the leakage test
      └─ Round 2  frozen ImageNet CNN features (5 backbones) + full-feature softmax heads
          └─ Round 3  standardise → PCA / Kernel PCA / LDA / SelectKBest → scale to [0, π]
              └─ Round 4  5 quantum encodings (ansatz fixed)                → angle encoding
                  └─ Round 5  3 ansätze × 2 depths, qubit sweep, gradient variance → RealAmplitudes, L = 4
                      └─ Round 6  final model vs classical controls, statistics, noise, circuit cost, leakage
```

Every choice (backbone, reduction, encoding, ansatz, depth, qubit count) is made on **validation
patients only**; test folds are never used for selection. Each round reads the saved outputs of
the earlier rounds and never rebuilds a split.

## Notebooks

| # | Notebook | What it does | Accelerator | Run time* |
|---|---|---|---|---|
| 1 | `hqml-brain-round1-dataset.ipynb` | Checks images, finds duplicates (MD5 + perceptual hash), builds patient-level folds with 15% validation patients per class, builds the image-level split | CPU | ~3 min |
| 2 | `hqml-brain-round2-features.ipynb` | Extracts frozen features from MobileNetV2, EfficientNetB0, ResNet50, DenseNet121 and Xception; trains a softmax head per fold under both splits | GPU (T4) | ~13 min |
| 3 | `hqml-brain-round3-reduction.ipynb` | 5 backbones × 4 reduction methods × 4, 6, 8, 10 dimensions, scored by a logistic-regression probe; selects DenseNet121 + PCA at 8 dimensions | CPU | ~5 min |
| 4 | `hqml-brain-round4-encoding.ipynb` | Writes the shared circuit library `hqml_lib.py`; compares angle, angle + phase, ZZ feature map, amplitude and re-uploading encodings (5 folds × 3 seeds) | CPU | ~1.3 h |
| 5 | `hqml-brain-round5-vqc.ipynb` | RealAmplitudes, EfficientSU2 and TwoLocal at L = 2, 4 (5 folds × 2 seeds); qubit sweep 4–10; gradient-variance (barren-plateau) analysis | CPU | ~4.1 h |
| 6 | `hqml-brain-round6-final.ipynb` | Final hybrid (5 folds × 5 seeds); classical controls; McNemar, corrected resampled t-test, patient-level bootstrap; Qiskit circuit cost; depolarising and shot noise; leakage experiment | CPU | ~6.7 h |

\*Measured run times of the published versions on Kaggle (4 CPU threads). Rounds 4–6 save results
after every run, so an interrupted session can be resumed by rerunning in the same session.

## Data

- **Source:** Figshare brain tumour dataset, Cheng (2017), https://doi.org/10.6084/m9.figshare.1512427.v5
  (T1-weighted contrast-enhanced MRI; meningioma 708, glioma 1,426, pituitary 930 slices).
- **Converted images:** the original MATLAB files were converted to 8-bit PNG by per-image
  min–max scaling and published as the Kaggle dataset `shahriarsultanramit/hqml-brain`
  (folder `brain_tumor_png/`, containing `metadata.csv` and `images/`). `metadata.csv` holds
  each slice's file path, label, patient ID, official fold and original image size.
- The dataset itself is not redistributed in this repository.

## How to run (Kaggle)

1. Create six Kaggle notebooks from the files above, in order, with **Internet ON**.
2. **Round 1:** add the `hqml-brain` dataset (*Add Data*). Its path is set in `META_PATH`
   in the third code cell; change it if your copy of the dataset is elsewhere.
3. **Each later round:** attach the outputs of all earlier rounds (*Add Data → Notebook Output*).
   Round 2 also needs the `hqml-brain` dataset, because it reads the images.
4. Set the accelerator as in the table: GPU for Round 2, CPU for the rest.
5. Run all cells. Rounds 4 and 5 print a runtime estimate before the long grids start.

Files from earlier rounds are found automatically: the `resolve()` helper searches
`/kaggle/working` first and then everything under `/kaggle/input`.

### Running outside Kaggle

The notebooks use Kaggle paths (`/kaggle/input`, `/kaggle/working`). To run locally, either create
those folders, or change `OUT` and the search paths in `resolve()` in each notebook.

## Software

| Package | Version |
|---|---|
| Python | 3.13 |
| TensorFlow | 2.21.0 (Round 2) |
| PyTorch | 2.11.0 (CPU) |
| PennyLane | 0.45.1 |
| Qiskit | 2.6.2 (Round 6) |
| scikit-learn | *[version]* |
| SciPy | *[version]* |
| statsmodels | *[version]* |
| imagehash | installed by Round 1 with `pip` |

PennyLane and Qiskit are installed with `pip` at the top of the notebooks that use them; the
other packages come with the Kaggle Python image.

## Protocol details

- **Splits:** official five-fold patient-level index of the dataset (`cvind.mat`), verified to
  share no patients across folds. In each fold, 15% of the training patients of each class are
  held out for validation (28–29 patients). Seed 42.
- **Leakage split:** five-fold stratified split by slice, used only for the leakage experiment;
  99.2–99.8% of its test slices have their patient in training.
- **Features:** frozen ImageNet backbones, 224 × 224 input, global average pooling; extracted once
  and cached (`X_{backbone}.npy`, rows in `folds.csv` order).
- **Reduction:** fitted on training patients of each fold only, then scaled to [0, π] with
  validation and test values clipped.
- **Hybrid model:** angle encoding (RY), RealAmplitudes with 4 repetitions (linear CNOT chain),
  ⟨Z⟩ on every qubit, linear readout to 3 classes; 40 circuit + 27 readout parameters.
  Exact state-vector simulation (PennyLane `default.qubit`, backpropagation).
- **Training:** Adam, learning rate 0.01, batch 32, class-weighted cross-entropy, early stopping
  on validation loss (patience 6), at most 30 epochs (Round 4) or 50 (Rounds 5–6).
- **Noise:** trained weights evaluated under depolarising noise (PennyLane `default.mixed`,
  p = 0.001–0.02 per gate) and finite shots (100–10,000); inference only.

## Main outputs

| File | Produced by | Contents |
|---|---|---|
| `folds.csv`, `dataset_meta.json` | Round 1 | Split assignment of every slice; dataset statistics |
| `X_{backbone}.npy`, `y_all.npy` | Round 2 | Cached CNN features and labels |
| `classical_cnn_results.csv` | Round 2 | Full-feature CNN heads, both splits |
| `Z_{backbone}_{method}_n{n}_f{k}.npy`, `reduction_choice.json` | Round 3 | Reduced features per fold; selected representation |
| `hqml_lib.py` | Round 4 | Circuits, training loop and metrics, shared by Rounds 4–6 |
| `encoding_results.csv`, `encoding_choice.json` | Round 4 | Encoding comparison |
| `ansatz_results.csv`, `qubit_sweep_results.csv`, `gradient_variance.csv` | Round 5 | Circuit comparison, qubit sweep, trainability |
| `final_master_table.csv`, `statistical_tests.csv` | Round 6 | All models and significance tests |
| `qiskit_circuit_cost.csv` | Round 6 | Transpiled depth and CX count, all-to-all and linear chain |
| `noise_results.csv`, `leakage_results.csv`, `verdict.json` | Round 6 | Noise study, leakage experiment, key numbers |
| `fig_r*.png` | all rounds | Paper figures |

## Citation

If you use this code, please cite the paper:

```
[citation — to be added after publication]
```

and the dataset:

```
Cheng, J. (2017). Brain tumor dataset. figshare. https://doi.org/10.6084/m9.figshare.1512427.v5
Cheng, J., et al. (2015). Enhanced performance of brain tumor classification via tumor region
augmentation and partition. PLoS ONE, 10(10), e0140381.
```

## Authors

- Shahriar Sultan Ramit — Department of Computer Science and Engineering, Daffodil International University
- AKM Kamrul Islam — Computer Science and Engineering, North Carolina A&T State University
- Md Mahmudul Hasan — Computing and Information Science, Faculty of Science and Engineering, Anglia Ruskin University
- Sheak Rashed Haider Noori — Department of Computer Science and Engineering, Daffodil International University
- Masud Rana Rashel — Department of Computer Science and Engineering, Daffodil International University
- Md Sadekur Rahaman — Department of Computer Science and Engineering, Daffodil International University

## License

*[license — to be chosen]*
