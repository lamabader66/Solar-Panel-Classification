## Model B: Convolutional Neural Network

### Setup
Model B uses the same fixed split as Model A (train 544 / validation 117 / test 117; duplicates removed before splitting), images resized to 224x224, a fixed random seed (42) and balanced class weights computed on the training set (Physical-Damage, the smallest class, gets the largest weight). Data augmentation (horizontal flip, small rotation and zoom, brightness and contrast changes) is applied to the training set only. Both models are trained with Adam and the sparse categorical cross-entropy loss. Early Stopping monitors validation loss (patience 10, best weights restored) and the learning rate is halved when validation loss stops improving. The validation set was used for Early Stopping and for choosing between the two models; the test set was used once, at the end.

### Two candidates
**Custom CNN (from scratch).** Five Conv-BatchNorm-ReLU-MaxPool blocks (32, 64, 128, 128, 256 filters), global average pooling, dropout 0.4 and a 6-way softmax (539,366 parameters, learning rate 1e-3). Training stopped after 43 epochs (best epoch 33). With only 544 training images the validation curve is noisy, and training accuracy (about 0.82) stays above validation accuracy (about 0.72).

**MobileNetV2 transfer learning.** MobileNetV2 pretrained on ImageNet, with a new head (global average pooling, dropout 0.3, softmax; 2,265,670 parameters in total). Phase 1 trains only the head (learning rate 1e-3, 30 epochs, best validation loss 0.538 at epoch 24). Phase 2 unfreezes the last 30 layers with learning rate 1e-5 (12 epochs, BatchNorm layers kept frozen). Phase 2 did not help: training accuracy rose to about 0.98 while validation accuracy stayed near 0.80 and validation loss did not fall below the phase 1 value (best 0.563 in phase 2), a sign of mild overfitting. Almost all of the gain therefore comes from the pretrained features.

### Model selection (validation set)
| Candidate | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Custom CNN | 0.726 | 0.727 | 0.727 |
| MobileNetV2 | 0.812 | 0.829 | 0.812 |

MobileNetV2 has the higher validation macro-F1 and is the final Model B.

### Test results (117 images)
| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| **Model B: MobileNetV2** | **0.812** | **0.799** | **0.811** |
| Custom CNN | 0.667 | 0.644 | 0.661 |
| Model A: Random Forest | 0.684 | 0.670 | 0.684 |

Validation macro-F1 (0.829) and test macro-F1 (0.799) are close, so the model choice did not overfit the validation set. Model B improves on Model A by about 13 points in accuracy and macro-F1. The custom CNN is at the level of Model A, which shows that the gain comes mainly from transfer learning and not from using a neural network as such. Model A was refitted on train + validation, whereas Model B was not (the validation set is needed for Early Stopping), so the comparison does not favour Model B.

Per-class results of Model B on the test set:

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Bird-drop | 0.857 | 0.818 | 0.837 | 22 |
| Clean | 0.711 | 0.964 | 0.818 | 28 |
| Dusty | 0.846 | 0.815 | 0.830 | 27 |
| Electrical-damage | 0.917 | 0.786 | 0.846 | 14 |
| Physical-Damage | 0.750 | 0.667 | 0.706 | 9 |
| Snow-Covered | 0.917 | 0.647 | 0.759 | 17 |

### Error analysis
Of the 117 test images, 22 are misclassified. The most frequent confusions are:
- **Dusty -> Clean (4) and Snow-Covered -> Clean (4).** Light dust and thin snow cover change the panel's appearance only slightly, so the model often falls back to the largest "normal-looking" class. This is why Clean has the highest recall (0.96) but the lowest precision (0.71). Electrical-damage -> Clean (2) follows the same pattern.
- **Physical-Damage -> Bird-drop (2).** Physical-Damage has the fewest images (69 in the dataset, 9 in the test set), so its recall of 0.67 rests on 9 images and one image changes it by 11 points. It is still clearly better than Model A (recall 0.44, 4 of 9 images).

### Limitations
- The test set is small (117 images, 9 in the smallest class), so differences of a few points are within noise.
- Fine-tuning gave no measurable benefit and overfit slightly; a lower learning rate, fewer unfrozen layers or stronger augmentation could be tried.
- Results can vary slightly between runs and machines despite the fixed seed.

Figures: `reports/figures/model_b_cnn_curves.png`, `model_b_mobilenetv2_curves.png`, `model_b_validation_comparison.png`, `model_b_confusion_matrix.png`.
