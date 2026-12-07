# Surgical scene segmentation on CholecSeg8k: a learning project

> **Status: work in progress.** This is a personal learning project, my first deep-learning project in PyTorch
> after building ML models from scratch in NumPy. It is not a clinical tool.

I trained a U-Net to label every pixel of laparoscopic gallbladder-removal (cholecystectomy) video
(liver, gallbladder, fat, surgical tools and more) and evaluated it on surgeries it never saw during training.
The notebook is written as a journal, mistakes included, because the mistakes were where most of the learning happened.

## What's in here

| Folder | Contents |
|---|---|
| `notebooks/` | `journal.ipynb`: the full project, step by step, with journal entries |
| `docs/` | Interactive viewers (ground truth vs model, frame by frame), served with GitHub Pages |
| `media/` | Figures and screenshots used in this README |

## Results

_TODO: final numbers on the held-out test surgeries (video12, video28, video37)._

## What I learned

_TODO: data leakage from random frame splits, classes that exist in only one surgery, per-class vs average metrics,
the three gallbladder failure modes, temporal smoothing._

## Data and licence

- **Dataset:** CholecSeg8k (Hong et al., 2020, [arXiv:2012.12453](https://arxiv.org/abs/2012.12453)), derived from
  Cholec80 (CAMMA, University of Strasbourg). Licensed **CC BY-NC-SA 4.0**. The dataset itself is not included here;
  download it from [Kaggle](https://www.kaggle.com/datasets/newslab/cholecseg8k).
- The viewers and videos in this repository contain frames derived from CholecSeg8k and are shared under the same
  **CC BY-NC-SA 4.0** licence (non-commercial, attribution, share-alike).
- Contains laparoscopic surgical footage.
