from flask import Flask, render_template, request
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import os

app = Flask(__name__)

# Data checking
DATA_FILE = "student_tree_data.csv"
if not os.path.exists(DATA_FILE):
    print(f"Error: {DATA_FILE} not found.")

# Load dataset and train model
try:
    data = pd.read_csv(DATA_FILE)
    X = data.drop("Result", axis=1)
    y = data["Result"]

    # Train model
    model = DecisionTreeClassifier(criterion='entropy', random_state=42)
    model.fit(X, y)
except Exception as e:
    print(f"Error training model: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        study = float(request.form['study'])
        attendance = float(request.form['attendance'])
        assignments = float(request.form['assignments'])
        internal = float(request.form['internal'])

        # Predict
        prediction = model.predict([[study, attendance, assignments, internal]])
        
        # Get probability/confidence if possible
        # Decision Trees don't always give smooth probabilities, but we can try
        # Actually, let's just stick to the text for simplicity as per user request
        
        result = str(prediction[0])  # 'Pass' or 'Fail'
        result_class = result.strip().lower()   # 'pass' or 'fail' → matches CSS
        
        return render_template('index.html',
                               prediction_text=f"🎓 Prediction: {result}",
                               result_class=result_class)
    except Exception as e:
        return render_template('index.html', 
                               prediction_text=f"Error: {str(e)}",
                               result_class="error")

if __name__ == "__main__":
    app.run(debug=True, port=5000)
