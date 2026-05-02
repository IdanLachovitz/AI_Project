import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression  # Updated to Logistic Regression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import resample


def execute_video_game_project():
    # 1. Data Acquisition
    source_file = "Video_Games_Sales_as_at_22_Dec_2016.csv"

    try:
        df = pd.read_csv(source_file)
        print("\n[INFO] Dataset loaded successfully.")
    except FileNotFoundError:
        print(f"\n[ERROR] File '{source_file}' not found.")
        return

    # 2. Data Exploration & Preprocessing
    print("[PROCESS] Cleaning dataset and handling missing values...")
    df = df.dropna(subset=['Global_Sales', 'Genre', 'Critic_Score', 'User_Score'])

    # Defining the Label: Hit = 1 (Sales > 1.0M), Not Hit = 0
    df['is_hit'] = (df['Global_Sales'] > 1.0).astype(int)

    # Encoding categorical data
    le = LabelEncoder()
    df['Genre_Code'] = le.fit_transform(df['Genre'])
    df['Platform_Code'] = le.fit_transform(df['Platform'])

    # Converting User_Score to numeric (handling 'tbd')
    df['User_Score'] = pd.to_numeric(df['User_Score'], errors='coerce')
    df = df.dropna(subset=['User_Score'])

    # 3. Feature Selection
    X = df[['Critic_Score', 'User_Score', 'Genre_Code', 'Platform_Code']]
    y = df['is_hit']

    # 4. Data Partitioning
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- BALANCING DATA (To avoid the "7 hits" problem) ---
    print("[PROCESS] Balancing training data using Oversampling...")
    train_combined = pd.concat([X_train, y_train], axis=1)
    not_hit = train_combined[train_combined.is_hit == 0]
    hit = train_combined[train_combined.is_hit == 1]

    hit_upsampled = resample(hit, replace=True, n_samples=len(not_hit), random_state=42)
    balanced_train = pd.concat([not_hit, hit_upsampled])

    X_train = balanced_train.drop('is_hit', axis=1)
    y_train = balanced_train['is_hit']

    # Standardizing features (Essential for Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Model Training - Logistic Regression
    print("[MODEL] Training Logistic Regression classifier...")
    # Using 'balanced' as an extra safety measure for weights
    model = LogisticRegression(class_weight='balanced', random_state=42)
    model.fit(X_train_scaled, y_train)

    # 6. Evaluation
    print("[INFO] Evaluating model performance...")
    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 45)
    print(f" FINAL MODEL ACCURACY: {accuracy:.2%}")
    print("=" * 45)
    print("\n--- Detailed Classification Metrics ---")
    print(classification_report(y_test, predictions, target_names=['Not Hit', 'Hit']))

    # 7. Visualizing Results
    print("\n[PLOT] Generating Confusion Matrix...")
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Hit', 'Hit'],
                yticklabels=['Not Hit', 'Hit'])
    plt.title('Video Game Success Prediction - Logistic Regression')
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.show()


if __name__ == "__main__":
    execute_video_game_project()