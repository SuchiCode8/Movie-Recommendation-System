import pandas as pd

movies = pd.read_csv("movies.csv")

print("Dataset Shape:", movies.shape)
print("\nColumns:")
print(movies.columns)

print("\nFirst 5 Rows:")
print(movies.head())