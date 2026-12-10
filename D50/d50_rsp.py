import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp
from flask import Flask, Response, render_template
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from d50_analyzer import read_records

# 이 파일이 있는 폴더 기준으로 경로를 잡는다 (어디서 실행해도 동작)
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
SAMPLE_DIR = BASE_DIR / "samples"
CSV_PATH = BASE_DIR / "events.csv"

# ESP32-CAM 영상 주소 (ESP32 의 IP 가 바뀌면 여기만 고친다. 노트북 웹캠으로 시험하려면 0)
URL = "http://192.168.1.21/stream"
CAMERA = "cam1"

# ---------------- d50_mediaPipe_rsp.py 에서 가져온 판독 부분 ----------------
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

# 손 뼈대: 어느 점 번호와 어느 점 번호를 선으로 잇는지 (0 손목, 4·8·12·16·20 손가락 끝)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# cv2.putText 는 한글을 못 쓰므로 영상 위에는 영어로 적는다
ENGLISH = {"바위": "ROCK", "가위": "SCISSORS", "보": "PAPER", "모름": "UNKNOWN"}


def detect_hand(frame):
    """사진 한 장에서 손의 21점을 찾아 결과를 돌려준다"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return detector.detect(image)


def count_fingers(result):
    """결과를 받아 -> 펴진 손가락 수(0~4, 엄지 제외)를 돌려준다"""
    if not result.hand_landmarks:
        return 0
    hand = result.hand_landmarks[0]            # 첫 번째 손의 21점
    count = 0
    # 끝점(8,12,16,20)이 두 번째 마디(6,10,14,18)보다 위(y가 작음)면 펴진 손가락
    for tip, joint in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if hand[tip].y < hand[joint].y:
            count += 1
    return count


def to_shape(result):
    """결과를 받아 -> "바위", "가위", "보", "모름" 중 하나를 돌려준다"""
    if not result.hand_landmarks:      # 손이 없으면 주먹(0개)과 헷갈리지 않게 먼저 거른다
        return "모름"
    count = count_fingers(result)
    if count == 0:
        return "바위"
    if count == 2:
        return "가위"
    if count == 4:
        return "보"
    return "모름"


def to_detail(name, result):
    """result.html 에 보여 줄 설명 문장을 만든다"""
    if result.hand_landmarks:
        return f"{name} : 펴진 손가락 {count_fingers(result)}개 (엄지 제외)"
    return f"{name} : 손을 찾지 못했습니다"


def save_event(camera, shape):
    """시각·카메라·모양을 events.csv 에 한 줄 추가한다"""
    with CSV_PATH.open("a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), camera, shape])


def draw(frame, result, shape):
    """손 21점과 뼈대, 판독 결과(영어)를 영상 위에 그린다 (d50_mediaPipe_rsp.py 의 show 에서 화면 띄우기만 뺌)"""
    h, w = frame.shape[:2]
    if result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
        for a, b in CONNECTIONS:
            cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
        for point in points:
            cv2.circle(frame, point, 3, (0, 255, 0), -1)
    cv2.putText(frame, ENGLISH[shape], (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return frame


# ---------------- ESP32 영상 판독 부분 ----------------
# 가장 최근의 카메라 판독 결과 (/result 페이지가 이 값을 보여 준다)
latest = {"result": "모름", "detail": "아직 영상을 판독하지 않았습니다. /video 를 먼저 열어 주세요"}


def generate_frames():
    """ESP32 영상을 한 장씩 읽어 판독하고, 그린 사진을 브라우저로 계속 보낸다"""
    before = "모름"
    cap = cv2.VideoCapture(URL)
    try:
        while True:
            success, frame = cap.read()
            if not success:
                latest["result"] = "모름"
                latest["detail"] = f"{URL} 영상을 읽을 수 없습니다"
                break
            result = detect_hand(frame)
            shape = to_shape(result)

            # d50_mediaPipe_rsp.py 의 check_change: 모양이 바뀔 때만 기록
            if shape != before:
                save_event(CAMERA, shape)
                print(shape)
                before = shape
            latest["result"] = shape
            latest["detail"] = to_detail(CAMERA, result)

            frame = draw(frame, result, shape)
            ok, jpg = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            # 사진을 한 장씩 이어 보내면 브라우저에서는 영상처럼 보인다
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
    finally:
        cap.release()      # 브라우저 탭을 닫으면 카메라 연결도 끊는다


# ---------------- 샘플 사진 판독 부분 ----------------
def sample_files():
    """samples 폴더의 사진 목록 (이름 순)"""
    return sorted(SAMPLE_DIR.glob("*.jpg"))


def analyze(path):
    """사진 한 장을 판독해 result.html 에 넘길 data 를 돌려준다"""
    frame = cv2.imread(str(path))
    if frame is None:
        return {"result": "모름", "detail": f"{path.name} 을(를) 열 수 없습니다"}
    result = detect_hand(frame)
    shape = to_shape(result)
    save_event(path.name, shape)
    return {"result": shape, "detail": to_detail(path.name, result)}


# ---------------- d50_app.py 에서 가져온 웹 부분 ----------------
app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html", title="내 AI 단독 페이지")


@app.route("/about")
def about():
    return render_template("about.html", title="이 페이지는 무엇인가")


@app.route("/video")
def video():
    """ESP32 영상을 실시간으로 판독해서 보여 주는 페이지"""
    return render_template("video.html", title="실시간 판독")


@app.route("/video_feed")
def video_feed():
    """video.html 의 <img> 가 이 주소에서 판독된 영상을 받아 간다"""
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/result")
def result():
    """ESP32 영상의 가장 최근 판독 결과"""
    return render_template("result.html", title="판독결과", data=latest)


@app.route("/sample")
@app.route("/sample/<int:n>")
def sample(n=0):
    """/sample 은 첫 번째 사진, /sample/1, /sample/2 ... 는 n 번째 사진을 판독"""
    files = sample_files()
    if not files:
        data = {"result": "모름", "detail": "samples 폴더에 사진이 없습니다"}
    else:
        data = analyze(files[n % len(files)])
    return render_template("result.html", title="사진 판독결과", data=data)


@app.route("/records")
def records():
    rows = read_records()
    return render_template("records.html", title="기록보기", rows=rows)


if __name__ == "__main__":
    print(f"ESP32 영상 주소: {URL}")
    print("브라우저에서 http://127.0.0.1:5050/video 를 열면 실시간 판독이 시작됩니다")
    # threaded=True: 영상을 보내는 동안에도 다른 페이지(/result, /records)를 열 수 있게 한다
    app.run(host="127.0.0.1", port=5050, threaded=True)
