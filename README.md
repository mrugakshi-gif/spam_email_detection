# Spam Email Detection Using Machine Learning

## 1. Introduction

Spam Email Detection is a college mini project that uses Machine Learning to automatically
classify an email or SMS message as either **Spam** or **Not Spam (Ham)**. The project
combines classic Natural Language Processing (NLP) feature extraction (TF-IDF) with a
Multinomial Naive Bayes classifier, and exposes the trained model through an interactive
Streamlit web application.

## 2. Problem Statement

Unsolicited spam messages are a widespread nuisance and can also carry phishing or fraud
attempts. Manually filtering such messages is inefficient and error-prone. This project aims
to build a lightweight, accurate, and easy-to-use machine learning system that can
automatically distinguish spam messages from legitimate ones based solely on their text
content.

## 3. Objectives

- Clean and prepare a labeled email/SMS dataset for machine learning.
- Convert raw text into numerical features using TF-IDF vectorization.
- Train a Multinomial Naive Bayes classifier to detect spam.
- Evaluate the model using standard classification metrics.
- Provide a simple, interactive web interface for real-time predictions.
- Present model performance through a dashboard.

## 4. Features

- Text preprocessing and dataset cleaning (null/duplicate removal, label encoding).
- TF-IDF based feature extraction with English stop-word filtering.
- Multinomial Naive Bayes spam classifier.
- Model persistence using Joblib (no retraining needed on every run).
- Clean Streamlit UI for entering and analyzing email text.
- Displays prediction result with a model confidence score.
- Dashboard tab showing accuracy, precision, recall, F1-score, and a confusion matrix.

## 5. Technologies Used

| Technology         | Purpose                                  |
|---------------------|-------------------------------------------|
| Python              | Core programming language                 |
| Pandas / NumPy      | Data loading and manipulation             |
| Scikit-learn        | TF-IDF vectorization, model, evaluation   |
| Multinomial Naive Bayes | Spam classification algorithm        |
| Streamlit           | Web application interface                 |
| Joblib              | Saving/loading trained model & vectorizer |
| Matplotlib          | Confusion matrix visualization            |

## 6. Project Architecture

```
spam-email-detection/
│
├── dataset/
│   └── spam.csv              # Labeled dataset (label, text)
├── app.py                    # Streamlit web application
├── train_model.py            # Data cleaning, training, evaluation, saving
├── spam_model.pkl            # Saved trained model (generated after training)
├── vectorizer.pkl            # Saved TF-IDF vectorizer (generated after training)
├── metrics.pkl                # Saved evaluation metrics (generated after training)
├── confusion_matrix.png       # Saved confusion matrix image (generated after training)
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## 7. Installation Instructions

### Step 1: Clone or copy the project folder

Place all project files in a folder named `spam-email-detection`, following the structure
shown above.

### Step 2: Create and activate a virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

## 8. How to Train the Model

Run the training script from the project's root folder:

```bash
python train_model.py
```

This will:
1. Load `dataset/spam.csv`.
2. Clean the data (remove nulls/duplicates, encode labels).
3. Split data into 80% training and 20% testing sets.
4. Vectorize text using TF-IDF.
5. Train a Multinomial Naive Bayes model.
6. Print evaluation metrics to the console.
7. Save `spam_model.pkl`, `vectorizer.pkl`, `metrics.pkl`, and `confusion_matrix.png`.

## 9. How to Run the Streamlit Application

After training the model, launch the web app:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (typically `http://localhost:8501`) in your
browser.

## 10. Machine Learning Workflow

```
Dataset
   ↓
Data Cleaning (remove nulls/duplicates, encode labels)
   ↓
Train/Test Split (80/20, stratified)
   ↓
TF-IDF Vectorization (max_features=5000, English stop words removed)
   ↓
Multinomial Naive Bayes
   ↓
Model Training
   ↓
Model Evaluation (Accuracy, Precision, Recall, F1-score, Confusion Matrix)
   ↓
Save Model + Vectorizer (Joblib)
   ↓
Streamlit Web Application
   ↓
User Enters Email
   ↓
Spam / Not Spam Prediction with Confidence Score
```

## 11. Model Evaluation

The model is evaluated on a held-out 20% test split using:

- **Accuracy** – overall proportion of correct predictions.
- **Precision** – proportion of predicted spam messages that are actually spam.
- **Recall** – proportion of actual spam messages correctly identified.
- **F1-score** – harmonic mean of precision and recall.
- **Confusion Matrix** – breakdown of true/false positives and negatives.

These metrics are printed to the console during training and are also displayed in the
Streamlit app's Dashboard tab, along with a confusion matrix image.

## 12. Future Improvements

- Experiment with other algorithms (Logistic Regression, SVM, Random Forest) for comparison.
- Add support for uploading `.eml` or raw email files with headers.
- Incorporate more advanced NLP preprocessing (lemmatization, n-grams).
- Expand the dataset with more diverse and recent spam examples.
- Add a feedback loop to let users flag misclassifications for retraining.
- Deploy the application on a cloud platform for public access.

## 13. Dataset Note

The dataset used (`dataset/spam.csv`) is based on the well-known SMS Spam Collection
dataset, which contains real-world SMS messages labeled as `spam` or `ham`. It was
reformatted into two columns, `label` and `text`, for consistency with this project's code.
