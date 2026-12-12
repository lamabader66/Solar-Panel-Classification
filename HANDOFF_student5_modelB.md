# Hand-off: Role 4 (Model B) -> Role 5 (Evaluation & Comparison)

## Final Model B
**MobileNetV2 (transfer learning)**, trained on the shared train split (544 images), Early Stopping on validation loss
(patience 10, best weights restored), class weights from `class_weights.json`, seed 42.
Note: unlike Model A, Model B was **not** refitted on train + val (validation is needed for Early Stopping).

| Set | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Validation, Custom CNN | 0.726 | 0.727 | 0.727 |
| Validation, MobileNetV2 | 0.812 | 0.829 | 0.812 |
| **Test, final Model B (117 images)** | 0.812 | 0.799 | 0.811 |
| Test, Custom CNN | 0.667 | 0.644 | 0.661 |
| Test, MobileNetV2 | 0.812 | 0.799 | 0.811 |

Model A for reference (test): accuracy 0.684, macro-F1 0.670.

## Files for you
| File | What it is |
|---|---|
| `reports/model_b_test_predictions.csv` | Final Model B, one row per test image, same order as `data/splits/test.csv`: `filepath`, `true_label`, `pred_label`, `true_id`, `pred_id`, `proba_<class>` for each class, `correct` |
| `reports/model_b_custom_cnn_test_predictions.csv`, `reports/model_b_mobilenetv2_test_predictions.csv` | Same format, for each candidate |
| `reports/model_b_results.json` | Parameters, epochs, validation and test metrics, per-class test metrics |
| `reports/model_b_*_history.csv` | Per-epoch loss/accuracy for both models |
| `models/model_b_final.keras` (+ the other candidate) | Saved Keras models |
| `reports/figures/model_b_*.png` | Curves, confusion matrix, validation comparison, augmentation preview |
| `reports/report_section_role4.md` | Model B section for the report |

## Using the model again
```python
import sys; sys.path.append("..")
import numpy as np, tensorflow as tf
from src import preprocessing as pp
X_test, y_test = pp.load_split_arrays("test")
model = tf.keras.models.load_model("../models/model_b_final.keras")
norm = "mobilenet"   # "mobilenet" -> [-1,1], "0-1" -> [0,1]
ds = pp.make_tf_dataset(X_test, y_test, training=False, norm=norm)
proba = model.predict(ds); pred = proba.argmax(1)
```

## Notes for the comparison
- Compare with Model A on the **same test set** and with **macro-F1** as the main metric.
- Physical-Damage recall (Model B): 0.67 on 9 images (Model A: 0.44).
- For Grad-CAM with MobileNetV2: the base is a nested layer named `mobilenetv2_1.00_224`; its last conv activation is `out_relu`.
  For the custom CNN, use the last `re_lu` layer before `global_average_pooling2d`.
- Results can differ slightly between runs/machines (GPU non-determinism), even with the fixed seed.
