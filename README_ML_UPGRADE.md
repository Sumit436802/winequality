# Wine Quality Prediction – ML Upgrade

## Project Overview
This project predicts whether a wine is GOOD or BAD using machine learning.

- GOOD: Quality >= 7
- BAD: Quality < 7

## Dataset
- Dataset: WineQT.csv
- Total records: 1,143
- Input features: 11 chemical properties
- Target: Binary classification

## Machine Learning Algorithms
We compare six algorithms:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Random Forest
5. Extra Trees
6. Hist Gradient Boosting

## Best Model
Extra Trees Classifier was selected based on Precision-Recall AUC and tuned using GridSearchCV.

## Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 90.39% |
| Balanced Accuracy | 78.71% |
| Precision (GOOD) | 66.67% |
| Recall (GOOD) | 62.50% |
| F1 Score (GOOD) | 64.52% |
| ROC-AUC | 89.72% |
| PR-AUC | 74.24% |

## Project Structure

- `train_model.py` – Model training and evaluation
- `requirements.txt` – Python dependencies
- `artifacts/` – Trained model and evaluation results
- `WineQuality.ipynb` – Original notebook

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train_model.py --data WineQT.csv
```

## Future Improvements
- Build an interactive web interface.
- Connect the trained model to a prediction API.
- Improve model evaluation and user experience.

## Disclaimer
This model provides an educational prediction based on chemical features. It is not a laboratory test or food-safety certification.
