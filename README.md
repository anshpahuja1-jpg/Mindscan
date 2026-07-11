# MindScan

A machine learning tool that predicts the likelihood a tech-industry employee will seek mental health treatment, based on real workplace survey data.

**Live demo:** https://mindscan-qlb0.onrender.com
*(Free-tier hosting — the app may take 30-60 seconds to wake up if it's been idle.)*

## What it does

Users answer 23 questions about their workplace, demographics, and attitudes toward mental health at work. A trained Random Forest model returns a prediction — "Likely" or "Less likely" to seek treatment — along with a confidence score.

This is a machine learning demonstration, not a diagnostic tool. It does not screen for or diagnose any condition.

## The model

- **Dataset:** OSMI Mental Health in Tech Survey (2014), 1,259 real respondents
- **Test accuracy:** 84%
- **Cross-validation accuracy:** 82.3% (mean across 5 folds)
- **Baseline comparison:** 50.6% (majority-class guess) — confirming genuine predictive lift, not an inflated number from class imbalance

### Data cleaning
- Filtered invalid `Age` entries (raw data included values like -1726 and 100 billion)
- Consolidated 40+ inconsistent free-text `Gender` entries into 3 standardized categories
- Handled missing values in `self_employed` and `work_interfere` with different strategies based on why each was likely missing

### Feature importance & leakage check
The single strongest predictor, `work_interfere`, accounted for 34.7% of the model's decision-making — over 4x the next-highest feature. To check whether this was genuine signal or leakage, I retrained the model with that feature removed:

| Model | Accuracy |
|---|---|
| With `work_interfere` | 84% |
| Without `work_interfere` | 74.5% |
| Majority-class baseline | 50.6% |

The remaining features alone still substantially outperform baseline, confirming `work_interfere` is a strong legitimate predictor rather than a near-restatement of the target.

### SQL analysis
Separately queried the cleaned data with SQL to check real-world patterns behind the model's findings:

- Respondents with a family history of mental illness sought treatment at **74.0%**, versus **35.4%** without — corroborating `family_history`'s importance in the trained model.
- Company size and remote-work status showed weak, inconsistent relationships with treatment-seeking — consistent with their low importance in the model.

## Tech stack

Python, scikit-learn, pandas, Flask, SQLite, joblib

## Running locally

```bash
git clone https://github.com/anshpahuja1-jpg/Mindscan.git
cd Mindscan
pip install -r requirements.txt
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.

## Disclaimer

This tool is built on public survey data for demonstration purposes. It does not provide medical advice, diagnosis, or treatment recommendations. If you're concerned about your mental health, please speak with a qualified professional.