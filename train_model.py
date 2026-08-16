"""
train_model.py
----------------
Trains a Multinomial Naive Bayes spam classifier on an email/SMS dataset
using TF-IDF features, evaluates it, and saves the trained model and
vectorizer to disk using Joblib.

Run this script BEFORE launching the Streamlit app (app.py), since the
app only loads the saved model/vectorizer and does not train them itself.

Usage:
    python train_model.py
"""

import os
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# ---------------------------------------------------------------------------
# Configuration (relative paths so the script works on any OS / any location)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "spam.csv")
MODEL_PATH = os.path.join(BASE_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.pkl")
CONFUSION_MATRIX_IMG = os.path.join(BASE_DIR, "confusion_matrix.png")

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 5000


def load_dataset(path: str) -> pd.DataFrame:
    """Load the dataset and validate that required columns exist."""
    if not os.path.exists(path):
        print(f"ERROR: Dataset not found at '{path}'.")
        print("Please make sure 'spam.csv' exists inside the 'dataset' folder.")
        sys.exit(1)

    df = pd.read_csv(path, encoding="latin-1")

    if "label" not in df.columns or "text" not in df.columns:
        print("ERROR: Dataset must contain 'label' and 'text' columns.")
        sys.exit(1)

    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic cleaning: drop nulls/duplicates, encode labels."""
    df = df[["label", "text"]].copy()

    # Remove rows with missing values
    df.dropna(inplace=True)

    # Remove duplicate messages
    df.drop_duplicates(inplace=True)

    # Normalize label text (in case of stray whitespace/case issues)
    df["label"] = df["label"].str.strip().str.lower()

    # Keep only valid labels
    df = df[df["label"].isin(["ham", "spam"])]

    # Basic text cleaning: lowercase + collapse extra whitespace.
    # (Stop-word removal and heavier normalization are handled by TF-IDF.)
    df["text"] = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Convert labels into numerical values: ham = 0, spam = 1
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    df.reset_index(drop=True, inplace=True)
    return df


def train_and_evaluate(df: pd.DataFrame):
    """Split data, vectorize text, train the model, and evaluate it."""
    X = df["text"]
    y = df["label_num"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Feature extraction using TF-IDF
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=MAX_FEATURES,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train the Multinomial Naive Bayes classifier
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    # Predictions on the test set
    y_pred = model.predict(X_test_tfidf)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Ham", "Spam"])
    cm = confusion_matrix(y_test, y_pred)

    print("\n===== MODEL EVALUATION =====")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nClassification Report:\n")
    print(report)
    print("Confusion Matrix:\n", cm)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "test_size": len(y_test),
        "train_size": len(y_train),
    }

    return model, vectorizer, metrics


def save_confusion_matrix_plot(cm, output_path: str):
    """Save a confusion matrix plot styled to match the Streamlit app's
    dark 'security console' theme, so the dashboard looks cohesive."""
    bg_color = "#0A0F1E"
    panel_color = "#141D38"
    text_color = "#E8ECF7"
    grid_color = "#26315A"

    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "spam_shield", ["#141D38", "#3E63D6", "#5B8CFF"]
    )

    fig, ax = plt.subplots(figsize=(5, 4.2))
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(panel_color)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Ham", "Spam"]
    )
    disp.plot(ax=ax, cmap=cmap, colorbar=False, values_format="d")

    ax.set_title("Confusion Matrix", color=text_color, fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label", color=text_color)
    ax.set_ylabel("True Label", color=text_color)
    ax.tick_params(colors=text_color)
    for spine in ax.spines.values():
        spine.set_color(grid_color)

    # Make the count text inside cells readable on both light/dark cells
    for text in ax.texts:
        text.set_color("#FFFFFF")
        text.set_fontweight("bold")

    fig.tight_layout()
    fig.savefig(output_path, facecolor=bg_color, dpi=150)
    plt.close(fig)


def main():
    print("Loading dataset...")
    df = load_dataset(DATASET_PATH)

    print("Cleaning dataset...")
    df = clean_dataset(df)
    print(f"Dataset ready: {len(df)} rows after cleaning.")

    print("Training model...")
    model, vectorizer, metrics = train_and_evaluate(df)

    print("Saving model and vectorizer...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(metrics, METRICS_PATH)

    print("Saving confusion matrix plot...")
    save_confusion_matrix_plot(metrics["confusion_matrix"], CONFUSION_MATRIX_IMG)

    print("\nDone! The following files were created:")
    print(f" - {MODEL_PATH}")
    print(f" - {VECTORIZER_PATH}")
    print(f" - {METRICS_PATH}")
    print(f" - {CONFUSION_MATRIX_IMG}")
    print("\nYou can now run the Streamlit app using: streamlit run app.py")


if __name__ == "__main__":
    main()
