# d51_app.py
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, jsonify, render_template, request

from d51_analyzer import InvalidPhoto, analyze, read_records, save_event

app = Flask(__name__)
app.json.ensure_ascii =False
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
UPLOAD_DIR = Path(__file__).with_name("uploads")
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}


@app.route("/")
def home():
    return render_template("index.html", title="내 AI 판독 페이지")


@app.route("/about")
def about():
    return render_template("about.html", title="이 페이지는 무엇인가")


@app.route("/records")
def records():
    rows = read_records()
    return render_template("records.html", title="기록 보기", rows=rows)


@app.route("/upload")
def upload():
    return render_template("upload.html", title="사진 올리기")

def analyze_upload():
    photo = request.files.get("image")
    if not photo or not photo.filename:
        raise InvalidPhoto("사진 파일을 선택해 주세요.")

    if Path(photo.filename).suffix.lower() not in PHOTO_SUFFIXES:
        raise InvalidPhoto("JPG 또는 PNG 사진을 골라 주세요.")

    UPLOAD_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=UPLOAD_DIR) as folder:
        image_path = Path(folder) / "photo"
        photo.save(image_path)
        return analyze(image_path)


@app.errorhandler(413)
def too_large(error):
    message = "사진이 포함된 요청은 5 MiB 이하여야 합니다. 더 작은 사진을 골라 주세요."
    if request.endpoint == "api_analyze":
        return jsonify(error=message), 413
    return render_template("upload.html", title="사진 올리기", error=message), 413



@app.route("/result", methods=["GET", "POST"])
def result():
    if request.method == "GET":
        return render_template("result.html", title="판독 결과")

    try:
        data = analyze_upload()
    except InvalidPhoto as error:
        return render_template("upload.html", title="사진 올리기", error=str(error)), 400

    if data["result"] != "판독 불가":
        save_event(data["result"])
    return render_template("result.html", title="판독 결과", data=data)

@app.route("/api_analyze", methods=["POST"])
@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    try:
        data = analyze_upload()
    except InvalidPhoto as error:
        return jsonify(error=str(error)), 400
    return jsonify(data=data), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
