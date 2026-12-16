# Amazon-ML-Challenge

Smart Product Pricing for the Amazon ML Challenge 2025: predict a product's `price` from its catalog text and image using TF-IDF text features, pretrained ResNet50 image embeddings and an Optuna-tuned XGBoost / LightGBM / Ridge ensemble.

The repo holds three iterations of one pipeline (`model.py`, `model_v2.py`, `model_v3.py`) plus a small process-monitor script. **`model_v3.py` is the latest** (last commits on 2025-10-13 touch v3).

## Problem

Given `catalog_content` (free text) and `image_link` for each product, predict `price`. The metric implemented in the code is SMAPE (`calculate_smape`):

`mean(|pred - true| / ((|true| + |pred|) / 2)) * 100`

(v3 guards a zero denominator with `1e-10`.) The submission file has columns `sample_id` and `price`.

## Data columns used in code

| Column | File | Use |
|---|---|---|
| `sample_id` | train/test | copied to the submission |
| `catalog_content` | train/test | cleaned and vectorised (text features) |
| `image_link` | train/test | basename is used to find the local image file |
| `price` | train only | regression target |

## Pipeline (v3)

```mermaid
flowchart LR
    CSV[(train.csv / test.csv)] --> T[catalog_content<br/>clean: lowercase + regex]
    CSV --> I[image_link<br/>local image file]
    T --> TF[TF-IDF<br/>150 features, 1-2 grams]
    I --> R[ResNet50 pooled output<br/>first 512 dims kept]
    TF --> C[concatenate<br/>662 features]
    R --> C
    C --> S[80/20 split<br/>random_state 42]
    S --> O[Optuna per model<br/>30 trials, 3-fold KFold SMAPE]
    O --> M[XGBoost + LightGBM + Ridge<br/>RobustScaler, refit on all rows]
    M --> E[mean of 3 predictions<br/>clipped at 0]
    E --> OUT[test_out.csv]
```

- **Text cleaning** (`TextFeatureExtractor.preprocess_text`): missing values (`pd.isna`) become `""`, text is lowercased, non-alphanumerics replaced by spaces via `re.sub`, whitespace collapsed.
- **Text features**: `TfidfVectorizer(max_features=150, ngram_range=(1, 2), min_df=5, max_df=0.85, sublinear_tf=True)`.
- **Image features** (`ImageFeatureExtractor`): torchvision ResNet50 with pretrained weights and the final fully connected layer removed (frozen feature extractor, no training). The 2048-d pooled vector is truncated to its first 512 values (`flatten()[:feature_dim]`), not a learned reduction. Missing or unreadable images become zero vectors.
- **Models**: `xgboost`, `lightgbm`, `ridge`, each with RobustScaler; final prediction is the plain mean of the three, floored at 0. The target is used as-is (no log transform in v3).
- **Optuna** (`N_OPTUNA_TRIALS = 30`, minimise SMAPE, default sampler): searches n_estimators, max_depth, learning_rate, subsample, colsample_bytree, reg_alpha, reg_lambda, plus min_child_weight/gamma (XGBoost), min_child_samples (LightGBM) or alpha (Ridge). The objective is the mean SMAPE over a 3-fold shuffled `KFold` (seed 42) on the 80% training split.
- **Caching**: fitted TF-IDF vectorizer (`cache/text_model_*.pkl`), image features (`cache/image_features_*.npy`) and best Optuna params (`cache/hyperparams_*.json`) are reused when `Config.USE_CACHE` is true. Delete `cache/` after changing feature settings.
- Config also contains `N_FOLDS = 5`, but the code path actually used is `KFold(n_splits=3)`.

## Versions

| File | Text | Image | Models and tuning |
|---|---|---|---|
| `model.py` (v1) | handcrafted regex/count features (incl. item-pack-quantity parsing) + MiniLM sentence embeddings (`sentence-transformers`, optional; TF-IDF fallback) | ResNet50 features, download via the organisers' `src.utils.download_images` (not in this repo) | `StackingRegressor` of XGBoost, LightGBM, CatBoost with Ridge meta-model, `log1p` target, 3-fold CV; no Optuna |
| `model_v2.py` | TF-IDF 100-d (also `word2vec` option; the `glove` option is actually another TF-IDF) | ResNet50, 2048-d | single model (default XGBoost), **Optuna 50 trials** scored on one 80/20 hold-out split |
| `model_v3.py` (latest) | TF-IDF 150-d, stricter `min_df`/`max_df` | ResNet50 truncated to 512-d | **XGBoost + LightGBM + Ridge mean ensemble, Optuna 30 trials with 3-fold KFold inside the objective**; shallower trees and stronger regularisation (comments label it "anti-overfitting") |

`montior.py` (sic; the filename is misspelled, and a pending hygiene PR renames it to `monitor.py`) is an unrelated utility that watches Python processes' CPU and memory with `psutil` so you can tell whether training is stuck.

## Tech stack

Python, pandas, NumPy, scikit-learn (TF-IDF, KFold, RobustScaler, Ridge, split), XGBoost, LightGBM, Optuna, PyTorch + torchvision (ResNet50), Pillow, tqdm. Older versions also use CatBoost, sentence-transformers and gensim; the monitor uses psutil. See `requirements.txt` if present on your branch.

## How to run (v3)

The dataset and images are **not** in this repo. `Config` in `model_v3.py` expects:

```
Data/student_resource/dataset/train.csv
Data/student_resource/dataset/test.csv
images/train/<basename of image_link>
images/test/<basename of image_link>
```

Image files must already be downloaded and named as the last path component of `image_link` (v3 has no downloader). Missing folders produce zero image features with a warning; missing individual files are counted and zero-filled.

```bash
pip install -r requirements.txt     # added by the repo-hygiene PR; until it is merged, install the packages listed above
python model_v3.py
```

This tunes and fits the three models, writes `models/pipeline_v2.pkl` and `test_out.csv`, and logs a validation SMAPE. v2 is run with `python model_v2.py` (needs an existing `submission/` directory because it writes `submission/test_out.csv`). No API keys or environment variables are used.

## Testing

There are no tests in this repo.

## Results

The final SMAPE and the leaderboard rank are **not recorded** in this repo or its code, so none are reported here.

Caveat on the validation numbers the scripts print: in v2 and v3 the final models are refit on **all** training rows (`model.fit(X, y)`) and the SMAPE is then computed on the validation 20%, which those models have already seen. That printed value is therefore optimistic and is not a clean hold-out score. The Optuna scores are computed before the refit and are the only partly out-of-sample numbers (and only for the 80% split).

## Limitations

- No recorded score, rank or dataset size; no tests; no pinned dependency versions.
- Optuna in v3 tunes on unscaled features while the final fit uses `RobustScaler`.
- v1 downloads images under numeric names via an external utility, whereas v3 looks them up by URL basename; mixing them silently yields zero-vector image features.
- Duplicate pipeline versions live side by side instead of one maintained module.
