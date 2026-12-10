import cv2
from ultralytics import YOLO

URL = "http://192.168.1.21/stream"

model = YOLO("yolo26n-pose.pt")
cap = cv2.VideoCapture(URL)

while True:
    success, frame = cap.read()
    if not success:
        break
    #frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    result = model.predict(frame, conf=0.25, verbose=False)[0]
    cv2.imshow("DW502 D43", result.plot())
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()

