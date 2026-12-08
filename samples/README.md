# Sample X-rays

Three images from the **test split** (never used for training or model selection), included so visitors to the
live demo can try the app without uploading their own image.

| File | Ground truth | Model result (threshold 0.50) |
|---|---|---|
| `normal_IM-0009-0001.jpeg` | NORMAL | NORMAL (score 0.023) |
| `pneumonia_person100_bacteria_477.jpeg` | PNEUMONIA | PNEUMONIA (score 0.999) |
| `normal_misclassified_IM-0001-0001.jpeg` | NORMAL | **PNEUMONIA (score 0.862), a false positive** |

The third image is included on purpose: the model's main weakness is specificity (64% on the test set).

**Source and license:** Kermany, D., Zhang, K., Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT)
and Chest X-Ray Images for Classification*, Mendeley Data, v2. doi:10.17632/rscbjbr9sj.2. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Redistributed via the Kaggle dataset
"Chest X-Ray Images (Pneumonia)" by Paul Mooney. Images are unmodified.
