import csv
import time
import cv2
from ultralytics import YOLO

URL = "http://YOUR_ESP32_IP/stream"
model = YOLO("yolo26n-pose.pt")


def save_event(raised):
    with open("events.csv", "a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), "cam1", raised])


def predict_pose(frame):
    """사진 한 장을 받아 -> 사람의 17점 결과를 돌려준다"""
    result = model.predict(frame, conf=0.25, verbose=False)[0]
    return result


def is_hand_raised(result):
    """결과를 받아 -> 손을 들었으면 True, 사람이 없거나 아니면 False를 돌려준다"""
    raised = False

    if result.keypoints is not None and len(result.keypoints.xy) > 0:
        p = result.keypoints.xy[0]
        c = result.keypoints.conf[0]

        left_up = c[9] > 0.5 and p[9][1] < p[5][1]
        right_up = c[10] > 0.5 and p[10][1] < p[6][1]

        raised = bool(left_up or right_up)

    return raised


def show(result):
    """결과를 받아 -> 뼈대 화면을 띄우고, ESC가 눌렸으면 True를 돌려준다"""
    cv2.imshow("D45", result.plot())

    if cv2.waitKey(1) == 27:
        return True

    return False


def main():
    """사진 읽기부터 기록까지 반복하는 일을 모은다"""
    before = False
    cap = cv2.VideoCapture(URL)

    while True:
        success, frame = cap.read()

        if not success:
            break

        result = predict_pose(frame)
        raised = is_hand_raised(result)

        if raised != before:
            save_event(raised)
            print("손 듦" if raised else "손 내림")
            before = raised

        if show(result):
            break

    cap.release()
    cv2.destroyAllWindows()


main()