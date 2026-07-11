import sqlite3
import pandas as pd

# Load and clean the same way train_model.py does (age filter + gender consolidation)
df = pd.read_csv("dataset/survey.csv")
df = df[(df['Age'] >= 18) & (df['Age'] <= 100)]

def clean_gender(g):
    g = str(g).strip().lower()
    if g in ['male', 'm', 'man', 'cis male', 'cis man', 'malr', 'mail', 'maile', 'make']:
        return 'Male'
    elif g in ['female', 'f', 'woman', 'cis female', 'femake', 'femail']:
        return 'Female'
    return 'Other'
df['Gender'] = df['Gender'].apply(clean_gender)

# Store cleaned data in SQLite
conn = sqlite3.connect("mindscan.db")
df.to_sql("survey", conn, if_exists="replace", index=False)

# Real analytical queries — treatment rate across demographic segments
queries = {
    "Treatment rate by family history": """
        SELECT family_history,
               COUNT(*) AS total,
               ROUND(100.0 * SUM(CASE WHEN treatment='Yes' THEN 1 ELSE 0 END) / COUNT(*), 1) AS treatment_pct
        FROM survey GROUP BY family_history;
    """,
    "Treatment rate by company size": """
        SELECT no_employees,
               COUNT(*) AS total,
               ROUND(100.0 * SUM(CASE WHEN treatment='Yes' THEN 1 ELSE 0 END) / COUNT(*), 1) AS treatment_pct
        FROM survey GROUP BY no_employees ORDER BY treatment_pct DESC;
    """,
    "Treatment rate by remote work": """
        SELECT remote_work,
               COUNT(*) AS total,
               ROUND(100.0 * SUM(CASE WHEN treatment='Yes' THEN 1 ELSE 0 END) / COUNT(*), 1) AS treatment_pct
        FROM survey GROUP BY remote_work;
    """,
}

for title, q in queries.items():
    print(f"\n--- {title} ---")
    print(pd.read_sql_query(q, conn).to_string(index=False))

conn.close()