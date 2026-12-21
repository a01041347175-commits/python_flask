# d51_app_v2.py : d51_app.py + CSV 직접 기록 추가
import csv
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, redirect, render_template, request, url_for

from d51_analyzer import CSV_PATH, InvalidPhoto, analyze, read_records, save_event

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
UPLOAD_DIR = Path(__file__).with_name("uploads")
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}


def add_record(camera, value):
    """입력받은 카메라 이름과 값을 현재 시각과 함께 CSV에 한 줄 추가한다."""
    with CSV_PATH.open("a", newline="", encoding="utf-8-sig") as csv_file:
        csv.writer(csv_file).writerow([time.strftime("%H:%M:%S"), camera, value])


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


@app.route("/add", methods=["GET", "POST"])
def add():
    if request.method == "GET":
        return render_template("add.html", title="기록 직접 추가")

    camera = request.form.get("camera", "").strip()
    value = request.form.get("value", "").strip()
    if not camera or not value:
        message = "카메라 이름과 기록 값을 모두 입력해 주세요."
        return render_template("add.html", title="기록 직접 추가", error=message), 400

    add_record(camera, value)
    # 저장 후 기록 화면으로 이동: 새로고침해도 중복 저장되지 않는다.
    return redirect(url_for("records"))


@app.route("/upload")
def upload():
    return render_template("upload.html", title="사진 올리기")


@app.errorhandler(413)
def too_large(error):
    message = "사진이 포함된 요청은 5 MiB 이하여야 합니다. 더 작은 사진을 골라 주세요."
    return render_template("upload.html", title="사진 올리기", error=message), 413


@app.route("/result", methods=["GET", "POST"])
def result():
    if request.method == "GET":
        return render_template("result.html", title="판독 결과")

    photo = request.files.get("image")
    if not photo or not photo.filename:
        message = "사진 파일을 선택해 주세요."
        return render_template("upload.html", title="사진 올리기", error=message), 400

    if Path(photo.filename).suffix.lower() not in PHOTO_SUFFIXES:
        message = "JPG 또는 PNG 사진을 골라 주세요."
        return render_template("upload.html", title="사진 올리기", error=message), 400

    UPLOAD_DIR.mkdir(exist_ok=True)
    try:
        with TemporaryDirectory(dir=UPLOAD_DIR) as folder:
            image_path = Path(folder) / "photo"
            photo.save(image_path)
            data = analyze(image_path)
    except InvalidPhoto as error:
        return render_template("upload.html", title="사진 올리기", error=str(error)), 400

    if data["result"] != "판독 불가":
        save_event(data["result"])

    return render_template("result.html", title="판독 결과", data=data)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
