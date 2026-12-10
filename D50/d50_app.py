from flask import Flask, render_template
from d50_analyzer import analyze, read_records

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html", title="내 AI 단독 페이지")

@app.route("/about")
def about():
    return render_template("about.html", title="이 페이지는 무엇인가")

@app.route("/result")
def result():
    data = analyze()
    return render_template("result.html", title="판독결과", data=data)

@app.route("/records")
def records():
    rows = read_records()
    return render_template("records.html", title="기록보기",rows=rows)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)