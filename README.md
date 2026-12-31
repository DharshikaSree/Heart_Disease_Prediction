# ❤️ Heart Disease Prediction System

A Machine Learning and Deep Learning-based web application that predicts the possibility of heart disease using clinical patient parameters.

The project combines **Genetic Algorithm (GA), Cuckoo Search Algorithm (CSA), Random Forest, and 1D Convolutional Neural Network (CNN)** to perform feature selection, model optimization, and classification.

The application is developed using Python and Flask, with a user-friendly web interface for entering clinical information and viewing prediction results.

---

## Application Demo

Watch the complete application demonstration:

[Click here to watch the Heart Disease Prediction Demo](demo/heart-disease-demo.mp4)

---

## 📌 Project Overview

Heart disease is a major health concern worldwide. Early identification of potential risk patterns using clinical data can support further medical evaluation.

This project implements a machine learning-based prediction system that analyzes patient health parameters and generates a prediction using trained classification models.

### Objectives

- Predict the possibility of heart disease using clinical parameters.
- Apply data preprocessing and feature scaling.
- Perform hybrid feature selection using GA and CSA.
- Optimize Random Forest classification using a Genetic Algorithm.
- Implement a 1D CNN for deep learning classification.
- Combine model predictions using a hard-voting mechanism.
- Develop a Flask-based web application.

---

## 🧠 Methodology

The project follows these major stages:

1. **Data Collection:** Load the heart disease dataset.
2. **Data Preprocessing:** Handle missing values and remove training outliers using the IQR method.
3. **Feature Scaling:** Apply Min-Max normalization.
4. **Feature Selection:** Use a hybrid Genetic Algorithm and Cuckoo Search Algorithm.
5. **Model Optimization:** Optimize Random Forest hyperparameters using a Genetic Algorithm.
6. **Classification:** Train Random Forest and 1D CNN models.
7. **Ensemble Prediction:** Combine predictions through hard voting, using Random Forest as the tie-breaker.
8. **Web Integration:** Deploy the trained models through a Flask application.

---

## ⚙️ Algorithms Used

### 1. Genetic Algorithm (GA)
Used for feature selection and Random Forest hyperparameter optimization.

### 2. Cuckoo Search Algorithm (CSA)
Combined with GA to perform hybrid feature selection.

### 3. Random Forest
An ensemble learning algorithm used for heart disease classification.

### 4. 1D Convolutional Neural Network (CNN)
A deep learning model used to identify patterns in clinical input features.

### 5. Hard Voting
Combines the binary predictions of Random Forest and CNN. When the predictions disagree, Random Forest is used as the tie-breaker.

---

## 📊 Dataset

- Dataset: `heart.csv`
- Total records: 303
- Input features: 13
- Target column: `num`
- Binary classification:
  - `0` – No heart disease
  - `1` – Heart disease present

### Preprocessing

- Missing value imputation using median values.
- IQR-based outlier removal on training data.
- Min-Max feature scaling.
- Stratified train-test split.
- Random state: 42.

The dataset is divided into 80% training data and 20% testing data.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Web Framework | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Development Environment | Visual Studio Code |

---

## 📂 Project Structure

```text
Heart_Disease_Prediction/
│
├── Dataset/
│   └── heart.csv
│
├── preprocessing/
│   └── data_preprocessing.py
│
├── feature_selection/
│   └── hybrid_ga_csa.py
│
├── optimization/
│   └── ga_rf_tuning.py
│
├── classification/
│   ├── train_random_forest.py
│   └── train_ensemble.py
│
├── models/
│   ├── random_forest_model.pkl
│   ├── cnn_model.keras
│   └── cnn_metadata.pkl
│
├── results/
│
├── app/
│   ├── __init__.py
│   └── routes.py
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── style.css
│   └── images/
│
├── main.py
├── predict.py
├── run_app.py
└── README.md
```

---

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Heart_Disease_Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Heart_Disease_Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

If a `requirements.txt` file is included:

```bash
pip install -r requirements.txt
```

Otherwise, install the required packages individually according to the project environment.

### 6. Run the Web Application

```bash
python run_app.py
```

### 7. Open in Browser

```text
http://127.0.0.1:5001/
```

Enter the 13 clinical parameters to generate a prediction.

**Important:** The trained model files must be available in the `models/` directory. If you need to retrain the models, follow the project's training pipeline before launching the application.

---

## 🌐 Application Features

- Modern healthcare-themed user interface.
- Patient clinical parameter input form.
- Heart disease prediction results.
- Random Forest and CNN individual model outputs.
- Disease and no-disease class probabilities.
- Hard-voting ensemble decision.
- Submitted patient information display.

---

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Machine Learning and Deep Learning.
- Data preprocessing and feature engineering.
- Metaheuristic optimization algorithms.
- Model training and evaluation.
- Flask application development.
- Integrating trained ML models into a web application.

---

## ⚠️ Disclaimer

This project is developed for academic and educational purposes only. The predictions are generated by machine learning models and are not medical diagnoses. They should not replace professional medical advice, diagnosis, or treatment.

---

## 👩‍💻 Developed By

**Dharshika Sree L**

Master of Computer Applications (MCA)

Interested in Machine Learning, Artificial Intelligence, and Software Development.

