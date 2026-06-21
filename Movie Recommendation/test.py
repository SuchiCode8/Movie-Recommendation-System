import pickle

model = pickle.load(open("movie_recommender.pkl", "rb"))

print("Model loaded successfully")
print(type(model))