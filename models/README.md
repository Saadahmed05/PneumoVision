# models/

Trained checkpoints are written here by `python -m src.train` and are git-ignored by default.

| File | Produced by |
|---|---|
| `efficientnet_best.keras` | `python -m src.train --model efficientnet` (best validation checkpoint) |
| `efficientnet_metadata.json` | same run: class order, image size, threshold, training info |
| `baseline_best.keras` / `baseline_metadata.json` | `python -m src.train --model baseline` |

The Streamlit app uses `models/efficientnet_best.keras` by default
(override with `PNEUMOVISION_MODEL_PATH`). Without a checkpoint, the app refuses to make predictions.

To deploy with a model, either commit the checkpoint deliberately (EfficientNetB0 is ~20 MB;
consider Git LFS) or download it at deploy time from storage you control.
