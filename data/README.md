# data/

The dataset is **not** included in this repository (size and licensing).

Place the extracted Kaggle dataset here so that this path exists:

```
data/chest_xray/train/NORMAL
data/chest_xray/train/PNEUMONIA
data/chest_xray/val/...
data/chest_xray/test/...
```

or keep it anywhere else and set `PNEUMOVISION_DATA_DIR` to the `chest_xray` folder.
The loader also detects the kagglehub cache (`~/.cache/kagglehub/...`) automatically.

Validate with:

```bash
python -m src.data_loader --validate
```

Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
(original: Kermany et al., Mendeley Data, doi:10.17632/rscbjbr9sj.2). Check the source page for license terms.
