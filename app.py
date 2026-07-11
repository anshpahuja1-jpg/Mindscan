from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load('model.joblib')
encoders = joblib.load('encoders.joblib')

FEATURE_ORDER = [
    'Age', 'Gender', 'Country', 'self_employed', 'family_history',
    'work_interfere', 'no_employees', 'remote_work', 'tech_company',
    'benefits', 'care_options', 'wellness_program', 'seek_help',
    'anonymity', 'leave', 'mental_health_consequence',
    'phys_health_consequence', 'coworkers', 'supervisor',
    'mental_health_interview', 'phys_health_interview',
    'mental_vs_physical', 'obs_consequence'
]
QUESTION_TEXT = {
    'Gender': 'What is your gender?',
    'Country': 'What country do you live in?',
    'self_employed': 'Are you self-employed?',
    'family_history': 'Do you have a family history of mental illness?',
    'work_interfere': 'If you have a mental health condition, do you feel it interferes with your work?',
    'no_employees': 'How many employees does your company have?',
    'remote_work': 'Do you work remotely (outside an office) at least 50% of the time?',
    'tech_company': 'Is your employer primarily a tech company?',
    'benefits': 'Does your employer provide mental health benefits as part of healthcare coverage?',
    'care_options': 'Do you know the mental health care options available under your employer-provided coverage?',
    'wellness_program': 'Has your employer discussed mental health as part of an employee wellness program?',
    'seek_help': 'Does your employer provide resources to learn about mental health and how to seek help?',
    'anonymity': 'Is your anonymity protected if you use mental health or substance abuse treatment resources?',
    'leave': 'How easy is it for you to take medical leave for a mental health condition?',
    'mental_health_consequence': 'Do you think discussing a mental health issue with your employer would have negative consequences?',
    'phys_health_consequence': 'Do you think discussing a physical health issue with your employer would have negative consequences?',
    'coworkers': 'Would you be willing to discuss a mental health issue with your coworkers?',
    'supervisor': 'Would you be willing to discuss a mental health issue with your direct supervisor?',
    'mental_health_interview': 'Would you bring up a mental health issue in a job interview?',
    'phys_health_interview': 'Would you bring up a physical health issue in a job interview?',
    'mental_vs_physical': 'Do you feel your employer takes mental health as seriously as physical health?',
    'obs_consequence': 'Have you observed negative consequences for coworkers with mental health conditions at your workplace?',
}
@app.route('/')
def form():
    options = {col: list(le.classes_) for col, le in encoders.items()}
    return render_template('form.html', options=options, feature_order=FEATURE_ORDER, question_text=QUESTION_TEXT)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        row = {}
        for col in FEATURE_ORDER:
            if col == 'Age':
                age = int(request.form['Age'])
                if age < 18 or age > 100:
                    return render_template('error.html', message="Age must be between 18 and 100.")
                row['Age'] = age
            else:
                raw_value = request.form[col]
                le = encoders[col]
                if raw_value not in le.classes_:
                    return render_template('error.html', message=f"Invalid value for {col}.")
                row[col] = le.transform([raw_value])[0]

        X_input = pd.DataFrame([row], columns=FEATURE_ORDER)
        prediction = model.predict(X_input)[0]
        probability = model.predict_proba(X_input)[0][1]

        result = "Likely to seek treatment" if prediction == 1 else "Less likely to seek treatment"
        confidence = round(probability * 100, 1) if prediction == 1 else round((1 - probability) * 100, 1)

        return render_template('result.html', result=result, confidence=confidence)

    except (KeyError, ValueError):
        return render_template('error.html', message="Please fill in every field before submitting.")


if __name__ == '__main__':
    app.run(debug=True)