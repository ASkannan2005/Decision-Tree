import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# 1. Generate Synthetic Data
def generate_data():
    np.random.seed(42)
    n_samples = 1000
    
    study_hours = np.random.randint(2, 30, n_samples)
    attendance = np.random.randint(40, 100, n_samples)
    previous_score = np.random.randint(30, 100, n_samples)
    extracurricular = np.random.choice(['Yes', 'No'], n_samples)
    
    # Calculate pass probability based on features
    # Base probability + weights for each feature
    pass_prob = (0.3 * study_hours / 30) + (0.4 * attendance / 100) + (0.3 * previous_score / 100)
    # Binary target: 1 if prob > threshold (with some noise)
    passed = (pass_prob + np.random.normal(0, 0.05, n_samples) > 0.5).astype(int)
    
    df = pd.DataFrame({
        'study_hours': study_hours,
        'attendance': attendance,
        'previous_score': previous_score,
        'extracurricular': extracurricular,
        'pass': passed
    })
    
    df.to_csv('student_data.csv', index=False)
    print("Dataset 'student_data.csv' created.")
    return df

# 2. Train Model
def train_model():
    if not os.path.exists('student_data.csv'):
        df = generate_data()
    else:
        df = pd.read_csv('student_data.csv')
    
    # Preprocessing
    le = LabelEncoder()
    df['extracurricular'] = le.fit_transform(df['extracurricular'])
    
    X = df.drop('pass', axis=1)
    y = df['pass']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Decision Tree Classifier
    model = DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    score = model.score(X_test, y_test)
    print(f"Model Accuracy: {score * 100:.2f}%")
    
    # Save model and label encoder
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('le.pkl', 'wb') as f:
        pickle.dump(le, f)
    
    print("Model and LabelEncoder saved.")

if __name__ == "__main__":
    train_model()
