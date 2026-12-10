import csv
import time
import cv2
from ultralytics import YOLO

URL = "http://192.168.0.84:8080/video"
model = YOLO("yolo26n-pose.pt")

def save_event(raised):
    with open("events.csv", "a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), "cam1", raised])

before = False
cap = cv2.VideoCapture(URL)
while(True):
    success, frame = cap.read()
    if not success:
        print("이게 문제인가?")
        break
    result = model.predict(frame, conf=0.25, verbose=False)[0]

    state = "손 내림"
    if len(result.keypoints.xy) > 0 :
        p = result.keypoints.xy[0]
        c = result.keypoints.conf[0]

        left_up = c[9] > 0.5 and p[9][1] < p[5][1]
        right_up = c[10] > 0.5 and p[10][1] < p[6][1]

        if left_up and right_up:
            state = "양손"
        elif left_up:
            state = "왼손"
        elif right_up:
            state = "오른손"

    if state != before:
        save_event(state)
        print(state)
        before = state

    cv2.imshow("D45", result.plot())
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
