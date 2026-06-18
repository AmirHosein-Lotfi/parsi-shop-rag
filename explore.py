import pandas as pd

df = pd.read_csv("data/digikala-comments.csv")

print("تعداد کل:", len(df))
print("body خالی:", df['body'].isna().sum())
print("body پر:", df['body'].notna().sum())
print("\nیه نمونه body:")
print(df['body'].dropna().iloc[0])