import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, redirect, render_template, request, send_from_directory

# d50_rsp.py 에서 만든 판독·기록 부분을 그대로 가져다 쓴다
from d50_rsp import detect_hand, to_shape, to_detail, draw, save_event
# d50_analyzer.py 의 기록 읽기를 그대로 쓴다
from d50_analyzer import read_records

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"      # 판독한 사진(뼈대를 그린 것)을 저장하는 폴더
UPLOAD_DIR.mkdir(exist_ok=True)

# 가장 최근에 올린 사진의 판독 결과 (/result 페이지가 이 값을 보여 준다)
latest = {"result": "모름", "detail": "아직 올린 사진이 없습니다. '사진올리기'에서 사진을 올려 주세요",
          "original": None, "image": None}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024    # 10MB 보다 큰 파일은 받지 않는다


def read_image(file):
    """업로드된 파일을 OpenCV 사진으로 바꾼다 (사진이 아니면 None)"""
    data = np.frombuffer(file.read(), np.uint8)
    # cv2.imread 는 한글 파일 이름을 못 읽어서, 파일 내용(바이트)을 바로 사진으로 바꾼다
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def analyze(file, frame):
    """사진을 판독해 latest 를 바꾸고, events.csv 에 기록한다"""
    result = detect_hand(frame)
    shape = to_shape(result)

    # 1초 안에 여러 장을 올려도 겹치지 않게 마이크로초까지 이름에 넣는다
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() // 1000 % 1000000:06d}"

    # 1) 내가 올린 사진 그대로 저장 (draw 가 frame 위에 그림을 그리므로 그 전에 저장한다)
    original = stem + "_원본.jpg"
    ok, jpg = cv2.imencode(".jpg", frame)
    (UPLOAD_DIR / original).write_bytes(jpg.tobytes())

    # 2) 손 뼈대를 그린 사진 저장
    name = stem + "_판독.jpg"
    ok, jpg = cv2.imencode(".jpg", draw(frame, result, shape))
    (UPLOAD_DIR / name).write_bytes(jpg.tobytes())

    latest["result"] = shape
    latest["detail"] = to_detail(file.filename, result)
    latest["original"] = original
    latest["image"] = name
    save_event(file.filename, shape)       # 기록보기의 '카메라' 칸에 사진 이름이 들어간다


# ---------------- d50_app.py 의 기존 틀 ----------------
@app.route("/")
def home():
    return render_template("index.html", title="내 AI 단독 페이지", pic=True)


@app.route("/about")
def about():
    return render_template("about.html", title="이 페이지는 무엇인가")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """GET: 사진 올리는 화면 / POST: 올린 사진을 판독하고 판독 결과 화면으로 이동"""
    message = ""
    if request.method == "POST":
        file = request.files.get("photo")
        if file is None or file.filename == "":
            message = "사진을 먼저 선택해 주세요"
        else:
            frame = read_image(file)
            if frame is None:
                message = f"{file.filename} 은(는) 사진 파일이 아닙니다"
            else:
                analyze(file, frame)
                return redirect("/result")
    return render_template("pic.html", title="사진올리기", message=message)


@app.route("/result")
def result():
    """가장 최근에 올린 사진의 판독 결과"""
    return render_template("result.html", title="판독결과", data=latest)


@app.route("/records")
def records():
    rows = read_records()
    return render_template("records.html", title="기록보기", rows=rows)


@app.route("/uploads/<name>")
def uploaded(name):
    """uploads 폴더의 사진을 브라우저에 보내 준다"""
    return send_from_directory(UPLOAD_DIR, name)


if __name__ == "__main__":
    print("브라우저에서 http://127.0.0.1:5052 를 여세요")
    # d50_rsp.py(5050), d50_rsp_game.py(5051)와 겹치지 않게 5052 포트를 쓴다
    app.run(host="127.0.0.1", port=5052)
