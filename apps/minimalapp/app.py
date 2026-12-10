from flask import Flask

app = Flask(__name__)

@app.route("/")
def index():
    return "Hello, Flaskbook"

@app.route("/about")
def about():
    return "This is about"

@app.route("/about2")
def about2():
    return "This is about2"

@app.route("/about3")
def about3():
    return "This is about3"

app.run(debug=True, port=5000)