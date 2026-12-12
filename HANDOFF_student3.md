# Hand-off: Role 2 (Preprocessing) → Role 3 (Model A: SVM / Random Forest)

## What is ready for you
| File | What it is |
|---|---|
| `data/splits/train.csv`, `val.csv`, `test.csv` | The fixed split (544 / 117 / 117 images), shared by every model |
| `data/splits/label_map.json` | Class to number: Bird-drop 0, Clean 1, Dusty 2, Electrical-damage 3, Physical-Damage 4, Snow-Covered 5 |
| `data/splits/class_weights.json` | Balanced class weights from the training set |
| `data/processed/hog_features.npz` | Features you can use directly: HOG (1,764 columns) and HSV colour histogram (48 columns) for train, val and test |
| `src/preprocessing.py` | Shared functions: `load_features()`, `load_split()`, `load_label_map()` |

You do **not** need the raw images to train Model A. The `.npz` file has everything.

## Starter code (notebook 03)
```python
import sys; sys.path.append("..")
import numpy as np
from src import preprocessing as pp

d = pp.load_features()
X_train = np.hstack([d["X_hog_train"], d["X_color_train"]]); y_train = d["y_train"]
X_val   = np.hstack([d["X_hog_val"],   d["X_color_val"]]);   y_val   = d["y_val"]
class_names = list(d["class_names"])

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
model = make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=pp.SEED))
```

Baseline already checked: default SVM, validation accuracy ≈ 0.66, macro-F1 ≈ 0.67 (HOG + colour); HOG only ≈ 0.63.
Your job is to beat that with Grid Search + Cross-Validation (e.g. `C`, `gamma`, `kernel`; try PCA, and/or Random Forest).

## Rules
1. **Don't re-split, and don't touch the test set** while tuning. Use cross-validation on the training set, or the validation set. Hand the final test results to Role 5.
2. **Keep the `StandardScaler` inside the Pipeline**, so inside cross-validation it's fitted on training folds only.
3. Use `class_weight="balanced"`. Physical-Damage has only 44 training images.
4. Use `random_state=pp.SEED` (42) everywhere.
5. Save your final model (`joblib.dump`) and the test predictions for Role 5.
