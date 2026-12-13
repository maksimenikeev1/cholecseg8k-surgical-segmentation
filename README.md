# Surgical scene segmentation on CholecSeg8k: a learning project

> This is a personal learning project, my first deep-learning project in PyTorch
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

## Setup (short version)

- **Data:** 8,080 annotated frames from 17 surgeries. Split **by surgery**, never by frame:
  11 surgeries for training (5,120 frames), 3 for validation (video20, video27, video43; 1,280 frames)
  and 3 for testing (video12, video28, video37; 1,680 frames).
- **Classes:** 10 (background, abdominal wall, liver, GI tract, fat, grasper, connective tissue, cystic duct, L-hook,
  gallbladder). Three classes that appear in only one surgery each (blood, hepatic vein, liver ligament) are ignored,
  because no split could evaluate them honestly.
- **Model:** U-Net with an ImageNet-pretrained ResNet-34 encoder (`segmentation_models_pytorch`), 256×448 input,
  cross-entropy + Dice loss, Adam (lr 1e-4, cosine schedule), 10 epochs, strong augmentation.
- **Metric:** mIoU = mean IoU over the classes present in that set, **excluding background**
  (background is easy and would inflate the number).

## Results

![Leakage, validation vs test, and per-surgery test scores](media/fig1_generalization.png)

*(a) The same model scored on random held-out frames from its training surgeries vs on surgeries it never saw.
(b) Per-class IoU on the validation vs test surgeries. (c) Test score per surgery: one unusual surgery drives the drop.*

### Three training runs (validation surgeries)

| Run | Change | Val mIoU (no background) |
|---|---|---|
| 1 | baseline, lr 3e-4 | 0.797 |
| 2 | lr 1e-4 + cosine schedule | 0.774 (more stable, not better) |
| 3 | + stronger augmentation | **0.803** → final model |

### Final test (opened once, with run 3)

**0.575 mIoU on three surgeries the model never saw** (validation had said 0.803).

| Class | Val | Test |
|---|---|---|
| abdominal wall | 0.923 | 0.753 |
| liver | 0.820 | 0.687 |
| GI tract | 0.644 | 0.523 |
| fat | 0.892 | 0.880 |
| grasper | 0.877 | 0.644 |
| connective tissue | not in val | 0.372 |
| cystic duct | not in val | 0.000 (only ~2 test frames: can't be evaluated) |
| L-hook | 0.770 | 0.760 |
| gallbladder | 0.697 | 0.554 |

On the 7 classes both sets share, test is **0.686** vs 0.803 on validation.

| Test surgery | mIoU (no background) |
|---|---|
| video28 | 0.767 (6 classes) |
| video37 | 0.742 (6 classes) |
| video12 | 0.508 (9 classes) |

Two of the three test surgeries land close to validation. **video12 pulls the average down.** It is unusual
(the only surgery with a hepatic vein, one of two with connective tissue), and its GI tract (0.29) and gallbladder (0.37)
collapse. I haven't yet worked out *why* it fails, so I'm not claiming a cause.

### Data leakage: splitting by frame vs by surgery

Same recipe as run 3, trained on a **random 80/20 frame split** of the 11 training surgeries, then graded two ways:

| Graded on | mIoU (no background) |
|---|---|
| random held-out frames from the same surgeries | **0.945** |
| validation surgeries it never saw | **0.771** |

The same model looks **22% better** (+0.17 mIoU) just from how the data was split. Neighbouring video frames are
near-duplicates, so a random split tests the model on frames it has effectively already seen.

| Class | Random frames | Unseen surgeries | Gap |
|---|---|---|---|
| GI tract | 0.923 | 0.496 | 0.427 |
| gallbladder | 0.947 | 0.679 | 0.268 |
| L-hook | 0.937 | 0.711 | 0.226 |
| liver | 0.967 | 0.835 | 0.132 |
| fat | 0.958 | 0.897 | 0.061 |
| grasper | 0.900 | 0.843 | 0.057 |
| abdominal wall | 0.981 | 0.937 | 0.044 |

The gap is biggest on the hard, variable classes and smallest on the big, consistent ones.

### Why the gallbladder fails: it often looks small

![Gallbladder IoU vs gallbladder size, with a failure example](media/fig2_gallbladder_size.png)

On the validation surgeries, the gallbladder scores ~0.7 when it fills ~10% of the frame (video20) and drops toward 0
when it fills under 1% (video43). In the example, the model labels 638 of the 661 gallbladder pixels as fat.
Caveat: frames within a surgery are consecutive video, so this is really three surgeries, not 640 independent points,
and within video27 size shows no clear trend. "Small" and "which surgery" are tangled together.

## What I learned

- **Split by surgery, or the number is fiction.** A random frame split inflated the score by 22% (table above).
- **The hard part is new surgeries, not new frames.** The model is ~0.95 on frames like ones it has seen, ~0.75–0.80
  on typical new surgeries, and ~0.51 on an unusual one. With only 3 test surgeries, one hard case moves the average a
  lot: more surgeries would help more than a fancier model.
- **Some classes can't be evaluated honestly.** Several structures exist in only 1–3 of 17 surgeries. I report
  that instead of a number.
- **Averages hide failures.** The gallbladder (the organ being removed) is one of the weakest classes, and its errors
  aren't random: (1) it spills into the fat covering it, (2) it fires on pale, shiny tissue, (3) it shrinks or vanishes
  when small, partly hidden, or covered by a tool.
- **Look at the data yourself.** My first mask plot was misleading (one value stretched the colour scale), and an AI
  assistant gave me a class list with invented names. Checking the image gallery caught both.
- **Temporal smoothing:** averaging predictions over neighbouring frames cut flicker by about 40% on 6 validation
  clips with no change in accuracy.

## Limitations

- 17 surgeries total, 3 for testing: test numbers are noisy.
- Low resolution (256×448) hurts thin structures like the L-hook and small gallbladder views.
- One frame at a time: the model has no memory of previous frames (smoothing is applied afterwards).
- The viewers show validation surgeries, not test surgeries.

## Data and licence

- **Dataset:** CholecSeg8k (Hong et al., 2020, [arXiv:2012.12453](https://arxiv.org/abs/2012.12453)), derived from
  Cholec80 (CAMMA, University of Strasbourg). Licensed **CC BY-NC-SA 4.0**. The dataset itself is not included here;
  download it from [Kaggle](https://www.kaggle.com/datasets/newslab/cholecseg8k).
- The viewers and videos in this repository contain frames derived from CholecSeg8k and are shared under the same
  **CC BY-NC-SA 4.0** licence (non-commercial, attribution, share-alike).
- Contains laparoscopic surgical footage.
