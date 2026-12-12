# Data Preprocessing

The raw dataset contains 869 images in six classes, saved in mixed formats (846 JPEG, 21 PNG, 2 MPO) and color modes (850 RGB, 19 RGBA). They come in 446 different sizes. Before training, the images were cleaned, standardized and split once. Every model then used this same version of the data, so their results can be compared fairly. The preprocessing code is in a shared module (`src/preprocessing.py`) that all project notebooks import.

**Duplicate handling.** We computed a SHA-256 hash for each file and found 74 groups of byte-identical images, containing 91 extra copies. Duplicates were removed *before* splitting. Otherwise one copy could land in the training set and an identical copy in the test set, and the model would look more accurate than it really is (data leakage). When all copies in a group had the same label, one copy was kept. Two groups had the same image filed under two different classes (one under Bird-drop and Physical-Damage, one under Bird-drop and Dusty), so at least one label in each was wrong. We reviewed both images by eye. Both clearly show bird droppings, so one copy of each was kept with the label Bird-drop. Every decision is recorded in `duplicate_handling_log.csv`. After this step, 778 unique images remained (91 copies removed). Bird-drop was the most affected class, going from 191 to 143 images. The downloaded archive also contains a sub-folder `Bird-drop/New` with 16 extra images. These were not part of the 869 images analysed during exploration, so they were left out to keep the whole team on the same data.

**Format standardization and resizing.** Every image was converted to 3-channel RGB:
- multi-frame MPO files were reduced to their first frame
- rotated phone photos were turned upright using their EXIF orientation tag
- transparent PNGs were placed on a white background

All images were then resized to 224 × 224 pixels, the input size used by the CNN and by MobileNetV2.

**Normalization.** Pixel values were scaled from 0–255 to 0–1 for the custom CNN, and to −1…1 for MobileNetV2, which was pretrained on that range. Small, consistent input values make neural-network training faster and more stable.

**Label encoding.** The class names were sorted alphabetically and mapped to integers 0–5 (Bird-drop = 0 … Snow-Covered = 5). The mapping was saved as `label_map.json`, so every model and confusion matrix uses the same numbering.

**Train / validation / test split.** The cleaned data was split 70 / 15 / 15 using a stratified split with a fixed random seed (42), which keeps the class proportions the same in each part. This matters because the largest class has about 2.8 times as many images as Physical-Damage. The split produced 544 training, 117 validation and 117 test images. It was saved as CSV files, and a check confirmed that no image hash appears in more than one split. Each part has one job:
- **Training set:** the model learns its weights from it.
- **Validation set:** used for hyperparameter tuning and early stopping.
- **Test set:** used once, for the final comparison.

To counter the class imbalance, balanced class weights were computed from the training labels.

**Data augmentation.** Augmentation was applied only to the training set, generating new variants on the fly in each epoch. It used:
- horizontal flips
- rotations of up to ±18°
- zoom of ±10%
- brightness and contrast changes of ±10%

These changes mimic different camera angles, distances and lighting. Vertical flips were not used, because snow and bird droppings have a natural orientation. Validation and test images were never augmented, so the evaluation reflects real, unmodified photos.

**Feature extraction for the classical model.** SVM and Random Forest cannot learn well from raw pixels, so each image was described with hand-crafted features:
- **HOG (Histogram of Oriented Gradients):** the image is converted to grayscale and resized to 128 × 128. HOG then records edge directions using 9 orientations, 16 × 16-pixel cells and 2 × 2-cell blocks. This gives 1,764 features that capture shapes such as cracks and broken glass.
- **HSV color histogram:** 48 features. HOG ignores color, which is the main cue separating Dusty, Snow-Covered and Clean panels.

Feature standardization is fitted inside the model's pipeline on the training data only, so no information from the validation or test sets leaks into training.

# Ethical Considerations and Social Implications

**Data ethics.** The dataset is publicly available on Kaggle and contains only photographs of solar panels, with no people or personal information, so privacy risk is minimal. We credit the dataset's source in the references and respect its license. The duplicate analysis showed that public datasets can contain mislabeled or repeated images. Reporting how we cleaned the data, rather than training on it unchecked, is part of using it responsibly and getting honest results.

**Reliability and bias.** The model only knows the conditions shown in about 870 images: certain panel types, camera angles, climates and lighting. It may perform worse on panels or environments that are under-represented, such as different panel technologies, desert dust that looks unlike the training examples, or drone images taken from far away. The minority classes (Physical-Damage and Electrical-damage) are also the most safety-critical. A model that misses them could leave a fire or electrical hazard undetected. For this reason we report per-class recall, not just overall accuracy, and we treat the system as a decision-support tool, not a replacement for a qualified inspector.

**Accountability and transparency.** A wrong prediction has real costs. A false "Clean" can delay a repair, and a false "Damaged" sends a technician out for nothing and wastes money. Users should know the model's measured error rates and limitations, and the final decision on repairs that affect safety should stay with a human. Explanation tools such as Grad-CAM, which show which part of the image drove the prediction, help users judge when to trust it.

**Social implications.** Automated inspection can make solar energy cheaper and more reliable. Faults are found earlier, cleaning can be scheduled when it is needed rather than on a fixed timetable, and large solar farms can be monitored by drones. This supports the shift to renewable energy and reduces wasted electricity. It may also change jobs in maintenance: some manual inspection work could be reduced, while new roles appear in drone operation and in reviewing the system's output. Deployment should therefore come with retraining for affected workers. If large operators adopt these tools well before small installers can afford to, the benefits may be shared unevenly.
