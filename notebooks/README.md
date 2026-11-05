# notebooks/

Exploratory notebooks go here. The production logic lives in `src/` so that it is
importable and tested; notebooks should import from it rather than duplicate it:

```python
import sys; sys.path.append("..")
from src.data_loader import find_dataset_root, validate_dataset, make_splits
from src.predict import Predictor
```

Suggested notebooks: dataset EDA, error analysis of `reports/<model>/predictions.csv`,
Grad-CAM review of false positives / false negatives.
