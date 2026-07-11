import pandas as pd
df = pd.read_csv("dataset/survey.csv")
print(df.shape)
print(df.columns.tolist())
print(df['treatment'].value_counts())
print(df.isnull().sum())
print(df['Age'].describe())
print(df['Gender'].unique())
print(df['work_interfere'].isnull().sum())