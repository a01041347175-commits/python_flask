import csv
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

URL = "http://192.168.1.191/stream"
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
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


def save_event(shape):
    """시각·카메라·모양을 events.csv 에 한 줄 추가한다"""
    with open("events.csv", "a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), "cam1", shape])


def check_change(shape, before):
    """이번 모양이 직전과 다르면 기록하고, 새 '직전 모양'을 돌려준다"""
    if shape != before:
        save_event(shape)
        print(shape)
    return shape


def show(frame, result):
    """손 21점을 점으로 찍어 화면을 띄우고, ESC 가 눌렸으면 True"""
    h, w = frame.shape[:2]
    if result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]]
        for a, b in CONNECTIONS:
            cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
        for point in points:
            cv2.circle(frame, point, 3, (0, 255, 0), -1)
    cv2.imshow("D46", frame)
    return cv2.waitKey(1) == 27


def main():
    before = "모름"
    cap = cv2.VideoCapture(URL)
    while True:
        success, frame = cap.read()
        if not success:
            break
        result = detect_hand(frame)
        before = check_change(to_shape(result), before)
        if show(frame, result):
            break
    cap.release()
    cv2.destroyAllWindows()


main()