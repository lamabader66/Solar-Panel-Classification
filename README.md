
# Solar Panel Image Classification

## 1. Project Overview
This project aims to classify solar panel images into six categories using Machine Learning and Deep Learning techniques.

The goal is to identify different solar panel conditions and faults through image classification.

## 2. Dataset
Dataset Source: [Solar Panel Images - Kaggle](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images)

The dataset contains six image classes:

1. Bird-drop
2. Clean
3. Dusty
4. Electrical-damage
5. Physical-Damage
6. Snow-Covered

The dataset will be explored and analyzed before preprocessing and model training.

## 3. Technologies
- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- OpenCV
- Scikit-learn
- TensorFlow
- Git and GitHub

## 4. Project Structure

```text
Solar-Panel-Classification/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_a.ipynb        # Model A: SVM & Random Forest (HOG + colour features)
│
├── models/                     # saved trained models (model_a_final.joblib)
├── src/
├── reports/
├── README.md
├── requirements.txt
└── .gitignore
```

## 5. Project Workflow
1. Dataset acquisition and exploration.
2. Data preprocessing and preparation.
3. Traditional Machine Learning model development.
4. CNN model development.
5. Model evaluation and comparison.

## 6. Team Contributions
Each team member is responsible for a specific stage of the project, including dataset exploration, preprocessing, model development, and evaluation.

## 7. Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 8. Dataset Note
The original dataset is not stored in this repository. Please download it from the Kaggle source and follow the project data organization instructions.
