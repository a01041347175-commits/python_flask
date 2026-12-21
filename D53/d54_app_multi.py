# =====================================================================
# 카메라 모니터링 프로그램 (영상 보기 + 녹화 + 얼굴/손 인식)
#
# [구동 순서]  코드 옆의 [①]~[⑨] 표시를 따라가면 됩니다.
#   ① 파일 실행  : 필요한 도구를 가져오고 설정값을 준비 (함수와 클래스는 '정의'만 됨)
#   ② 시작       : 맨 아래에서 인식 담당 스레드를 켜고 웹 서버를 시작
#   ③ 첫 접속    : 브라우저가 "/" 요청 -> home() 이 multi.html 화면을 보여줌
#   ④ 화면 추가  : [화면 추가] 클릭 -> add_screen() 이 Screen 을 만듦
#   ⑤ 영상 받기  : Screen 마다 스레드 1개가 카메라에서 사진을 계속 받음
#   ⑥ 인식       : 인식 스레드가 최신 사진에서 얼굴과 손을 찾아 콘솔에 기록
#   ⑦ 영상 보기  : <img> 가 /video/번호 요청 -> 사진을 계속 브라우저로 전송
#   ⑧ 버튼 동작  : 녹화 / 회전 / 연결해제
#   ⑨ 콘솔 갱신  : 브라우저가 1초마다 /logs 를 요청
#
# ⑤, ⑥, ⑦ 은 순서대로 한 번씩이 아니라 '동시에 계속' 반복됩니다.
# =====================================================================

# ----- [①] 도구 가져오기 -----
import math        # 두 점 사이의 거리 계산 (손가락 판단)
import os          # 파일, 폴더 경로
import shutil      # 파일 옮기기
import tempfile    # 임시 폴더 위치
import threading   # 여러 작업을 동시에 실행
import time        # 시각, 잠깐 쉬기

import cv2                 # 영상 받기, 그리기, 저장
import mediapipe as mp     # 얼굴, 손 인식
import numpy as np         # 검은 화면 만들기
from flask import Flask, Response, abort, jsonify, redirect, render_template, url_for, request
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# ----- [①] 설정값 -----
app = Flask(__name__)  # 웹 서버 만들기
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 이 .py 파일이 있는 폴더
REC_DIR = os.path.join(BASE_DIR, "rec")                # 녹화 파일을 저장할 폴더
MODEL_PATH = os.path.join(BASE_DIR, "blaze_face_short_range.tflite")  # 얼굴 검출 모델
HAND_MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")      # 손 인식 모델
FPS = 20          # 1초에 보내고 녹화하는 사진 수
MAX_SCREENS = 4   # 최대 화면 수

# ----- [①] 프로그램이 기억하는 정보 (서버를 끄면 사라짐) -----
screens = {}   # 화면 번호 : Screen (처음에는 비어 있음)
logs = []      # 콘솔창에 보여줄 문구 (최신 것이 앞)
angles = {}    # IP 주소 : 회전 각도 (화면을 다시 추가해도 기억)
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

# 손 뼈대: 어느 점 번호끼리 선으로 잇는지 (0 손목, 4·8·12·16·20 손가락 끝)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
# (이름, 손끝, 비교할 마디, 거리를 잴 기준점)  엄지만 새끼손가락 뿌리(17)가 기준
FINGERS = [("엄지", 4, 3, 17), ("검지", 8, 6, 0), ("중지", 12, 10, 0), ("약지", 16, 14, 0), ("새끼", 20, 18, 0)]

# 콘솔창에 문구 한 줄 추가
def add_log(text):
    logs.insert(0, f"[{time.strftime('%H:%M:%S')}] {text}")  # 맨 앞에 시각과 함께 넣기
    del logs[50:]  # 최근 50개만 보관

# 입력한 주소를 카메라 영상 주소로 바꾸기
def stream_url(address):
    # "http://..." 나 끝의 "/video"까지 붙여 넣어도 되도록 정리
    address = address.removeprefix("http://").rstrip("/").removesuffix("/video")
    if address.endswith(":8080"):               # 안드로이드 스마트폰 (IP Webcam 앱)
        return f"http://{address}/video"
    return f"http://{address}/stream"           # ESP32-CAM

# =====================================================================
# 화면 하나를 담당하는 설계도 (화면을 추가할 때마다 하나씩 만들어짐)
# =====================================================================
class Screen:
    # [④] 화면이 만들어질 때 처음 상태 준비
    def __init__(self, number, address):
        self.number = number       # 화면 번호 (1~4)
        self.address = address     # 카메라 IP 주소
        self.frame = None          # 가장 최근 사진
        self.faces = []            # 찾은 얼굴 위치 (x, y, 너비, 높이)
        self.hands = []            # 찾은 손 (점 21개 위치, 굽힌 손가락 이름)
        self.status = {"hand": "손이 없습니다"}  # 콘솔에 마지막으로 알린 판단
        self.candidate = {}        # 새로 나온 판단 (확인 중)
        self.stop_event = threading.Event()  # 촬영 담당자에게 "그만" 신호
        self.lock = threading.Lock()         # 사진과 녹화기를 한 번에 한 곳만 다루게 하는 자물쇠
        self.recording = False     # 녹화 중인지
        self.writer = None         # 녹화 파일을 쓰는 도구
        self.message = ""          # 화면 아래 안내 문구

    # ----- 카메라 연결 -----
    # [④] 촬영 담당 스레드 시작 (daemon=True: 서버가 꺼지면 함께 종료)
    def connect(self):
        threading.Thread(target=self.run, daemon=True).start()

    # [⑧] 연결해제할 때 마무리
    def close(self):
        self.stop_record()         # 녹화 중이면 저장
        self.stop_event.set()      # 촬영 스레드에게 "그만"

    # [⑤] 카메라에서 사진을 계속 받기
    def run(self):
        stop = self.stop_event
        while not stop.is_set():                                 # 바깥 반복: 끊기면 다시 연결
            capture = cv2.VideoCapture(stream_url(self.address))  # 카메라 접속
            while not stop.is_set():                             # 안쪽 반복: 사진 계속 받기
                ok, frame = capture.read()
                if not ok:
                    break
                self.update(frame)
            capture.release()   # 접속 끊기
            self.update(None)   # 신호 없음으로 표시
            stop.wait(2)        # 끊기면 2초 뒤 다시 연결

    # [⑤] 받은 사진을 최신 사진으로 저장
    def update(self, frame):
        with self.lock:
            if self.stop_event.is_set():   # 해제된 화면이면 무시
                return
            angle = angles.get(self.address, 0)
            if angle and frame is not None:
                frame = cv2.rotate(frame, ROTATIONS[angle])  # 보기, 녹화, 인식에 모두 적용
            self.frame = frame
            if self.recording and frame is not None:
                self.write(frame)          # 녹화 중이면 파일에도 기록

    # ----- 녹화 -----
    # [⑧] 녹화 시작
    def start_record(self):
        with self.lock:
            if self.recording:
                return
            # 녹화 중에는 임시 폴더에 저장
            self.temp_path = os.path.join(tempfile.gettempdir(), f"cam{self.number}_{time.time_ns()}.mp4")
            self.writer = None     # 녹화기는 첫 사진이 올 때 만듦
            self.recording = True
            self.message = "● 녹화 중"

    # [⑧] 사진 한 장을 녹화 파일에 쓰기
    def write(self, frame):
        if self.writer is None:    # 첫 사진의 크기에 맞춰 녹화기 만들기
            height, width = frame.shape[:2]
            self.size = (width, height)
            self.writer = cv2.VideoWriter(self.temp_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, self.size)
            self.started = time.time()  # 녹화 시작 시각
            self.written = 0            # 지금까지 쓴 사진 수

        frame = cv2.resize(frame, self.size)
        # 실제 흐른 시간만큼 사진을 채워서 재생 속도를 맞춤
        target = int((time.time() - self.started) * FPS) + 1
        while self.written < target:
            self.writer.write(frame)
            self.written += 1

    # [⑧] 녹화 정지 후 rec 폴더에 저장
    def stop_record(self):
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            if self.writer is None:    # 사진을 한 장도 못 받은 경우
                self.message = "받은 영상이 없어 저장하지 않았습니다."
                return
            self.writer.release()      # 영상 파일 마무리
            self.writer = None

            os.makedirs(REC_DIR, exist_ok=True)  # 정지할 때 rec 폴더 생성
            count = 1
            while os.path.exists(os.path.join(REC_DIR, f"cam{self.number}_{count:02d}.mp4")):
                count += 1             # 이미 있는 번호는 건너뛰기
            name = f"cam{self.number}_{count:02d}.mp4"
            shutil.move(self.temp_path, os.path.join(REC_DIR, name))  # 임시 폴더 -> rec 폴더
            self.message = f"저장 완료: rec/{name}"

# =====================================================================
# 얼굴 인식 (MediaPipe)
# =====================================================================
# [⑥] 얼굴 검출기 준비 (인식 스레드가 시작할 때 한 번만)
def create_detector():
    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        min_detection_confidence=0.5,  # 50% 이상 확실할 때만 얼굴로 판단
    )
    return vision.FaceDetector.create_from_options(options)

# [⑥] 사진에서 얼굴 위치 찾기
def find_faces(detector, frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe는 RGB 순서를 사용
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    boxes = [d.bounding_box for d in detector.detect(image).detections]
    return [(b.origin_x, b.origin_y, b.width, b.height) for b in boxes]

# =====================================================================
# 손 인식 (MediaPipe)
# =====================================================================
# [⑥] 손 검출기 준비 (인식 스레드가 시작할 때 한 번만)
def create_hand_detector():
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        num_hands=2,  # 양손까지
    )
    return vision.HandLandmarker.create_from_options(options)

# [⑥] 손의 점 21개로 굽힌 손가락 고르기
def bent_fingers(points):
    # 손끝이 마디보다 기준점에 가까우면 굽힌 것 (손이 기울어져도 판단 가능)
    return [name for name, tip, joint, base in FINGERS
            if math.dist(points[tip], points[base]) <= math.dist(points[joint], points[base])]

# [⑥] 사진에서 손 찾기
def find_hands(detector, frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    height, width = frame.shape[:2]
    hands = []
    for landmarks in detector.detect(image).hand_landmarks:
        # 0~1 비율 좌표를 실제 픽셀 좌표로 변환
        points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
        hands.append((points, bent_fingers(points)))
    return sorted(hands, key=lambda hand: hand[0][0])  # 화면 왼쪽 손부터

# [⑥] 굽힌 손가락 목록을 문장으로 바꾸기
def describe_hand(bent):
    if not bent:
        return "손 펴짐 (굽힌 손가락 0개)"
    if len(bent) == 5:
        return "주먹 (굽힌 손가락 5개)"
    return f"굽힌 손가락 {len(bent)}개 ({', '.join(bent)})"

# [⑥] 판단 결과를 콘솔에 알리기  (kind: "face" 또는 "hand")
def report(screen, kind, status):
    # 같은 판단이 두 번 연속일 때, 이전과 달라졌으면 콘솔에 기록
    if status == screen.candidate.get(kind) and status != screen.status.get(kind):
        screen.status[kind] = status
        add_log(f"화면 {screen.number}: {status}")
    screen.candidate[kind] = status

# [⑥] 화면 하나의 최신 사진 검사
def check_screen(face_detector, hand_detector, screen):
    frame = screen.frame
    if frame is None:              # 영상이 없으면 인식할 것도 없음
        screen.faces = []
        screen.hands = []
        report(screen, "face", "영상 신호 없음")
        return

    # 얼굴 검사: 얼굴이 있으면 사람으로 판단
    screen.faces = find_faces(face_detector, frame)
    if screen.faces:
        report(screen, "face", f"사람입니다 (얼굴 {len(screen.faces)}명)")
    else:
        report(screen, "face", "사람이 아닙니다 (얼굴 없음)")

    # 손 검사: 손마다 굽힌 손가락 수를 문장으로 만들기
    screen.hands = find_hands(hand_detector, frame)
    texts = [f"손{i} {describe_hand(bent)}" for i, (points, bent) in enumerate(screen.hands, 1)]
    report(screen, "hand", " / ".join(texts) or "손이 없습니다")

# [⑥] 인식 스레드: 모든 화면을 돌아가며 계속 검사
def detect_loop():
    face_detector = create_detector()
    hand_detector = create_hand_detector()
    while True:
        for screen in list(screens.values()):  # list(): 검사 중 화면이 삭제돼도 안전하게
            check_screen(face_detector, hand_detector, screen)
        time.sleep(0.2)  # 0.2초마다 검사

# [⑦] 손 뼈대와 손가락 상태를 사진 위에 그리기
def draw_hands(frame, hands):
    for points, bent in hands:
        for a, b in CONNECTIONS:
            cv2.line(frame, points[a], points[b], (255, 0, 0), 2)     # 뼈대 선 (파랑)
        for name, tip, joint, base in FINGERS:
            color = (0, 0, 255) if name in bent else (0, 255, 0)  # 굽힘 빨강, 펴짐 초록
            cv2.circle(frame, points[tip], 8, color, -1)
        x, y = points[0]  # 손목 옆에 개수 표시 (cv2는 한글을 못 써서 영어)
        cv2.putText(frame, f"bent: {len(bent)}", (x - 40, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

# =====================================================================
# 화면에 영상 보내기
# =====================================================================
# [⑦] 최신 사진을 JPG 로 바꿔 한 장씩 계속 내보내기
def video_frames(screen):
    black = np.zeros((480, 640, 3), np.uint8)    # 신호가 없을 때 보여줄 검은 화면
    while screens.get(screen.number) is screen:  # 삭제된 화면이면 종료
        frame = screen.frame
        if frame is None:
            frame = black
        else:
            frame = frame.copy()                  # 녹화 원본은 그대로 두기
            for x, y, width, height in screen.faces:
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)  # 얼굴 네모
            draw_hands(frame, screen.hands)
        encoded, buffer = cv2.imencode('.jpg', frame)  # JPG 압축
        if not encoded:
            break
        jpeg = buffer.tobytes()
        length = f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
        yield (                              # 한 장 보내고 다음 반복으로
            b"--frame\r\n"                   # 사진 사이의 경계선
            b"Content-Type: image/jpeg\r\n"
            + length
            + b"\r\n"
            + jpeg
            + b"\r\n"
        )
        time.sleep(1 / FPS)

# 번호에 해당하는 화면 찾기 (없으면 404 오류)
def get_screen(number):
    if number not in screens:
        abort(404)
    return screens[number]

# 메인 화면으로 돌아가기 (크게 보던 화면이 있으면 유지)
def back_home():
    return redirect(url_for("home", view=request.args.get("view")))

# =====================================================================
# 주소(라우트): 브라우저의 요청을 받는 곳
# =====================================================================
# [③] 메인 화면
@app.route("/")
def home():
    view = request.args.get("view", type=int)  # 크게 볼 화면 번호 (없으면 전체 보기)
    if view not in screens:
        view = None
    numbers = [view] if view else sorted(screens)
    return render_template("multi.html", screens=[screens[n] for n in numbers], view=view,
                           count=len(screens), max_screens=MAX_SCREENS, logs=logs)

# [④] 화면 추가
@app.route("/add", methods=["POST"])
def add_screen():
    address = request.form["address"].strip()  # 입력한 IP (앞뒤 공백 제거)
    free = [n for n in range(1, MAX_SCREENS + 1) if n not in screens]  # 빈 번호
    if not address:
        add_log("IP 주소를 입력해 주세요.")
    elif not free:
        add_log(f"화면은 최대 {MAX_SCREENS}개까지 추가할 수 있습니다.")
    else:
        number = free[0]
        screens[number] = Screen(number, address)
        screens[number].connect()              # 여기서 [⑤] 영상 받기 시작
        add_log(f"화면 {number} 추가 ({address})")
    return redirect(url_for("home"))

# [⑧] 연결해제 (화면 삭제)
@app.route("/disconnect/<int:number>", methods=["POST"])
def disconnect_camera(number):
    screen = get_screen(number)
    screen.close()
    del screens[number]
    add_log(f"화면 {number} 연결해제. {screen.message}")
    return redirect(url_for("home"))

# [⑧] 녹화 버튼 (누를 때마다 시작 <-> 정지)
@app.route("/record/<int:number>", methods=["POST"])
def record(number):
    screen = get_screen(number)
    if screen.recording:
        screen.stop_record()
        add_log(f"화면 {number}: {screen.message}")
    else:
        screen.start_record()
        add_log(f"화면 {number}: 녹화 시작")
    return back_home()

# [⑧] 회전 버튼 (누를 때마다 90도)
@app.route("/rotate/<int:number>", methods=["POST"])
def rotate(number):
    screen = get_screen(number)
    if screen.recording:            # 녹화 중에는 크기가 바뀌면 안 되므로 먼저 저장
        screen.stop_record()
        add_log(f"화면 {number}: {screen.message}")
    angles[screen.address] = (angles.get(screen.address, 0) + 90) % 360  # 360이 되면 0
    screen.faces = []   # 회전 전 위치의 표시는 지우기
    screen.hands = []
    add_log(f"화면 {number}: {angles[screen.address]}도 회전")
    return back_home()

# [⑨] 콘솔 문구 전달 (화면의 JavaScript 가 1초마다 요청)
@app.route("/logs")
def get_logs():
    return jsonify(logs)

# [⑦] 영상 전달 (<img src="/video/번호">)
@app.route("/video/<int:number>")
def video(number):
    return Response(
        video_frames(get_screen(number)),
        mimetype="multipart/x-mixed-replace; boundary=frame",  # 새 사진이 오면 바꿔 끼우기
    )

# ----- [②] 시작 지점: 이 파일을 직접 실행했을 때만 -----
if __name__ == "__main__":
    threading.Thread(target=detect_loop, daemon=True).start()  # 인식 스레드 켜기
    app.run(host="127.0.0.1", port=5050)                       # 웹 서버 시작 (내 PC에서만 접속)
