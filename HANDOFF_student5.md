# Hand-off: Role 3 (Model A) → Role 5 (Evaluation & Comparison)

## Final Model A
**Random Forest**: 500 trees, `max_features=0.1`, `min_samples_leaf=2`, `class_weight="balanced"`, `random_state=42`.
Input: HOG (1,764) + HSV colour histogram (48), stacked HOG first. Refitted on train + val (661 images).

| Test set (117 images) | Value |
|---|---|
| Accuracy | 0.684 |
| Macro-F1 | 0.670 |
| Weighted-F1 | 0.684 |

## Files for you
| File | What it is |
|---|---|
| `reports/model_a_test_predictions.csv` | One row per test image, same order as `data/splits/test.csv`: `true_label`, `pred_label`, ids, `proba_<class>` for each class, `correct` |
| `reports/model_a_results.json` | Parameters plus validation, repeated-CV and test metrics for the baseline, tuned SVM and tuned RF |
| `models/model_a_final.joblib` | The fitted pipeline (2.8 MB) |
| `reports/figures/model_a_*.png` | Confusion matrix, validation comparison, repeated-CV boxplot, SVM grid, RF feature importance |
| `reports/report_section_role3.md` | Model A section for the report |

## Using the model again
```python
import sys; sys.path.append("..")
import numpy as np, joblib
from src import preprocessing as pp
d = pp.load_features()
X_test = np.hstack([d["X_hog_test"], d["X_color_test"]])
model = joblib.load("../models/model_a_final.joblib")
pred = model.predict(X_test)
```

## Notes for the comparison
- The tuned SVM (val macro-F1 0.75) is a close runner-up. It lost only on the repeated-CV rule. Both are in the JSON if you want to show it.
- Main confusions: Dusty ↔ Bird-drop ↔ Snow-Covered. Physical-Damage recall is only 0.44 (9 test images). These are good places to look at whether Model B (CNN) does better.
- Compare with Model B on the **same test set** and with **macro-F1** as the main metric.
