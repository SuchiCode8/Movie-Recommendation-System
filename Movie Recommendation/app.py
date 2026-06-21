from flask import Flask, render_template, jsonify
from pipeline import recommend_movies   # your function

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("frontend.html")

@app.route("/recommend/<movie>")
def recommend(movie):
    recommendations = recommend_movies(movie)   # call your pipeline
    return jsonify(recommendations)

if __name__ == "__main__":
    app.run(debug=True)