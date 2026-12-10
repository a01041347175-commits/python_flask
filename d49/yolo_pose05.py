import csv
import time
import cv2
from ultralytics import YOLO

URL = "http://YOUR_ESP32_IP/stream"
model = YOLO("yolo26n-pose.pt")


def predict_pose(frame):
    """사진 한 장에서 사람의 17점을 찾아 결과를 돌려준다"""
    return model.predict(frame, conf=0.25, verbose=False)[0]


def hand_state(result):
    """결과를 받아 -> "양손", "왼손", "오른손", "없음" 중 하나를 돌려준다"""
    if len(result.keypoints.xy) == 0:
        return "없음"
    p = result.keypoints.xy[0]     # 첫 번째 사람의 17점 좌표
    c = result.keypoints.conf[0]   # 점마다 모델이 매긴 신뢰도
    left_up = c[9] > 0.5 and p[9][1] < p[5][1]      # 왼손목이 왼어깨보다 위
    right_up = c[10] > 0.5 and p[10][1] < p[6][1]   # 오른손목이 오른어깨보다 위
    if left_up and right_up:
        return "양손"
    if left_up:
        return "왼손"
    if right_up:
        return "오른손"
    return "없음"


def save_event(state):
    """시각·카메라·판정을 events.csv 에 한 줄 추가한다"""
    with open("events.csv", "a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), "cam1", state])


def check_change(state, before):
    """이번 판정이 직전과 다르면 기록하고, 새 '직전 판정'을 돌려준다"""
    if state != before:
        save_event(state)
        print(state)
    return state


def show(result):
    """뼈대가 그려진 화면을 띄우고, ESC 가 눌렸으면 True"""
    cv2.imshow("D45", result.plot())
    return cv2.waitKey(1) == 27


def main():
    before = "없음"
    cap = cv2.VideoCapture(URL)
    while True:
        success, frame = cap.read()
        if not success:
            break
        result = predict_pose(frame)
        before = check_change(hand_state(result), before)
        if show(result):
            break
    cap.release()
    cv2.destroyAllWindows()


main()