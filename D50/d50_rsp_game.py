import csv
import random
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, Response, redirect, render_template

# d50_rsp.py 에서 만든 판독 부분을 그대로 가져다 쓴다
# (d50_rsp.py 는 맨 끝이 if __name__ == "__main__": 이라서 import 해도 웹이 켜지지 않는다)
from d50_rsp import URL, detect_hand, to_shape, draw

BASE_DIR = Path(__file__).parent
GAME_CSV = BASE_DIR / "game_records.csv"     # 게임 기록은 events.csv 와 섞이지 않게 따로 저장

STABLE = 5          # 같은 모양이 5장 연속 나와야 "확정" (손 바꾸는 중간 모양은 무시)
COUNTDOWN = 3       # "가위바위보!" 후 몇 초 뒤에 판정할지

SHAPES = ["가위", "바위", "보"]
# (내 손, 컴퓨터 손) 이 이 목록에 있으면 내가 이긴다
WIN = [("가위", "보"), ("바위", "가위"), ("보", "바위")]

# 카메라 쪽이 계속 고쳐 쓰는 값: 확정된 손 모양, 브라우저로 보낼 최신 사진
camera = {"shape": "모름", "jpg": None, "message": "카메라 연결 중..."}
score = {"승": 0, "무": 0, "패": 0}


# ---------------- 카메라: 브라우저와 상관없이 계속 판독 ----------------
def camera_loop():
    """ESP32 영상을 계속 읽어 판독한다. 끊기면 2초 뒤 다시 연결한다"""
    while True:
        cap = cv2.VideoCapture(URL)
        candidate, same = "모름", 0           # 지금 보이는 모양과, 몇 장 연속인지
        while True:
            success, frame = cap.read()
            if not success:
                break
            result = detect_hand(frame)
            shape = to_shape(result)

            # 같은 모양이 STABLE 장 연속으로 나와야 확정한다 (흔들림 방지)
            if shape == candidate:
                same += 1
            else:
                candidate, same = shape, 1
            if same >= STABLE:
                camera["shape"] = shape

            frame = draw(frame, result, camera["shape"])
            ok, jpg = cv2.imencode(".jpg", frame)
            if ok:
                camera["jpg"] = jpg.tobytes()
                camera["message"] = ""
        cap.release()
        camera["shape"] = "모름"
        camera["jpg"] = None
        camera["message"] = f"{URL} 에 연결할 수 없습니다. 2초 뒤 다시 연결합니다"
        time.sleep(2)


def generate_frames():
    """camera_loop 가 만든 최신 사진을 브라우저로 계속 보낸다 (탭을 여러 개 열어도 ESP32 연결은 1개)"""
    while True:
        jpg = camera["jpg"]
        if jpg is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        time.sleep(0.05)


# ---------------- 게임 규칙 ----------------
def judge(me, com):
    """내 손과 컴퓨터 손을 받아 -> "승", "무", "패" 를 돌려준다"""
    if me == com:
        return "무"
    if (me, com) in WIN:
        return "승"
    return "패"


def save_game(me, com, outcome):
    """시각·내 손·컴퓨터 손·결과를 game_records.csv 에 한 줄 추가한다"""
    with GAME_CSV.open("a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), me, com, outcome])


def read_games(limit=10):
    """최근 게임 기록을 최신 것부터 limit 개 돌려준다"""
    if not GAME_CSV.exists():
        return []
    rows = []
    with GAME_CSV.open(encoding="utf-8-sig", newline="") as f:
        for fields in csv.reader(f):
            if len(fields) == 4:              # 깨진 줄은 건너뛴다
                rows.append({"time": fields[0], "me": fields[1],
                             "com": fields[2], "outcome": fields[3]})
    return rows[::-1][:limit]


# ---------------- 웹 ----------------
app = Flask(__name__)


@app.route("/")
def home():
    """게임 첫 화면: 영상, 점수, 시작 버튼, 최근 기록"""
    return render_template("game.html", title="가위바위보 게임",
                           score=score, camera=camera, games=read_games())


@app.route("/ready")
def ready():
    """'가위바위보!' 화면. COUNTDOWN 초 뒤 자동으로 /play 로 넘어간다"""
    return render_template("game_ready.html", title="가위바위보!", seconds=COUNTDOWN)


@app.route("/play")
def play():
    """이 순간 확정된 내 손과 컴퓨터의 무작위 손으로 승부를 낸다"""
    me = camera["shape"]
    com = random.choice(SHAPES)
    if me == "모름":
        # 손을 못 읽었으면 점수에 넣지 않고 다시 하게 한다
        return render_template("game_result.html", title="다시!",
                               me=me, com=com, outcome=None, score=score)
    outcome = judge(me, com)
    score[outcome] += 1
    save_game(me, com, outcome)
    return render_template("game_result.html", title="결과",
                           me=me, com=com, outcome=outcome, score=score)


@app.route("/reset")
def reset():
    """점수를 0:0:0 으로 되돌린다 (기록 파일은 그대로)"""
    for key in score:
        score[key] = 0
    return redirect("/")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    # 카메라 판독은 웹과 따로 돌아가게 한다 (daemon=True: 프로그램을 끄면 같이 꺼진다)
    threading.Thread(target=camera_loop, daemon=True).start()
    print(f"ESP32 영상 주소: {URL}")
    print("브라우저에서 http://127.0.0.1:5051 을 여세요")
    # d50_rsp.py(5050)와 겹치지 않게 5051 포트를 쓴다
    app.run(host="127.0.0.1", port=5051, threaded=True)
