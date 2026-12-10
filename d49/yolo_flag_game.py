# 청기백기 게임
# - 왼손 = 청기, 오른손 = 백기 (화면은 거울처럼 좌우 반전해서 보여준다)
# - 화면에 나온 명령대로 손을 올리거나 내린다. 제한 시간이 끝나는 순간의 손 모양으로 채점한다.
# - "~하지 마" 명령은 지금 상태를 그대로 유지하면 정답이다.
# - 목숨 3개. 다 잃으면 게임 끝 → R: 다시 시작, ESC: 종료
import csv
import random
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

URL = "http://YOUR_ESP32_IP/stream"
model = YOLO("yolo26n-pose.pt")

# cv2.putText 는 한글을 못 그려서 PIL + 맑은 고딕 폰트로 글자를 그린다
FONT_BIG = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 40)
FONT_SMALL = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 22)

FLAGS = ["청기", "백기"]
ACTIONS = ["올려", "내려", "올리지 마", "내리지 마"]
LIVES = 3


def predict_pose(frame):
    """사진 한 장에서 사람의 17점을 찾아 결과를 돌려준다"""
    return model.predict(frame, conf=0.25, verbose=False)[0]


def get_hands(result):
    """(왼손 올림, 오른손 올림)을 돌려준다. 사람이 없으면 (False, False)"""
    if len(result.keypoints.xy) == 0:
        return False, False
    p = result.keypoints.xy[0]     # 첫 번째 사람의 17점 좌표
    c = result.keypoints.conf[0]   # 점마다 모델이 매긴 신뢰도
    left_up = bool(c[9] > 0.5 and p[9][1] < p[5][1])
    right_up = bool(c[10] > 0.5 and p[10][1] < p[6][1])
    return left_up, right_up


def is_hand_raised(result):
    """손목이 어깨보다 위면 True, 사람이 없거나 아니면 False"""
    left_up, right_up = get_hands(result)
    return left_up or right_up


def save_event(raised):
    """시각·카메라·판정을 events.csv 에 한 줄 추가한다"""
    with open("events.csv", "a", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([time.strftime("%H:%M:%S"), "cam1", raised])


def make_command(blue, white):
    """명령을 하나 뽑고, (명령 글자, 정답 청기 상태, 정답 백기 상태)를 돌려준다"""
    flag = random.choice(FLAGS)
    action = random.choice(ACTIONS)
    command = f"{flag} {action}"

    if action == "올려":
        value = True
    elif action == "내려":
        value = False
    else:
        return command, blue, white   # '~하지 마'는 지금 상태 그대로가 정답

    if flag == "청기":
        blue = value
    else:
        white = value
    return command, blue, white


def time_limit(score):
    """점수가 오를수록 제한 시간이 짧아진다 (3초 → 최소 1.2초)"""
    return max(1.2, 3.0 - score * 0.1)


def draw_texts(img, lines):
    """lines = [(글자, (x, y), (R, G, B), 폰트), ...] 를 화면에 그린다"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, pos, color, font in lines:
        draw.text(pos, text, font=font, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def show(result, lines):
    """뼈대 + 글자를 그린 화면을 띄우고, 눌린 키 값을 돌려준다"""
    img = cv2.flip(result.plot(), 1)   # 거울처럼 좌우 반전: 왼손이 화면 왼쪽에 보인다
    img = draw_texts(img, lines)
    cv2.imshow("D45", img)
    return cv2.waitKey(1) & 0xFF


def main():
    cap = cv2.VideoCapture(URL)

    score, lives = 0, LIVES
    blue, white = False, False      # 명령대로 했을 때의 정답 상태
    command = "준비! 두 손을 내리세요"
    message = ""
    deadline = time.time() + 3      # 3초 뒤 첫 명령
    judging = False                 # 첫 '준비' 단계는 채점하지 않는다
    game_over = False

    while True:
        success, frame = cap.read()
        if not success:
            print("카메라 영상을 받지 못했습니다. URL 을 확인하세요.")
            break

        result = predict_pose(frame)
        left_up, right_up = get_hands(result)
        now = time.time()

        # 제한 시간이 끝나면 채점 → 다음 명령
        if not game_over and now >= deadline:
            if judging:
                if (left_up, right_up) == (blue, white):
                    score += 1
                    message = "정답!"
                else:
                    lives -= 1
                    message = "틀렸어요!"
                    blue, white = left_up, right_up   # 틀리면 지금 손 모양에서 다시 시작
                save_event(f"{command} → {message} (점수 {score}, 목숨 {lives})")
                print(f"{command} → {message}  점수 {score}  목숨 {lives}")

                if lives == 0:
                    game_over = True
                    save_event(f"게임 끝 - 최종 점수 {score}")

            if not game_over:
                command, blue, white = make_command(blue, white)
                deadline = now + time_limit(score)
                judging = True

        # 화면에 그릴 글자
        if game_over:
            lines = [
                (f"게임 끝! 점수 {score}", (20, 20), (255, 80, 80), FONT_BIG),
                ("R: 다시 시작   ESC: 종료", (20, 75), (255, 255, 255), FONT_SMALL),
            ]
        else:
            remain = max(0.0, deadline - now)
            lines = [
                (command, (20, 20), (255, 255, 0), FONT_BIG),
                (f"점수 {score}   목숨 {'♥' * lives}   남은 시간 {remain:.1f}초",
                 (20, 75), (255, 255, 255), FONT_SMALL),
                (f"내 손 → 청기 {'↑' if left_up else '↓'}   백기 {'↑' if right_up else '↓'}",
                 (20, 105), (150, 200, 255), FONT_SMALL),
                (message, (20, 135), (0, 255, 0) if message == "정답!" else (255, 80, 80), FONT_SMALL),
            ]

        key = show(result, lines)
        if key == 27:                       # ESC
            break
        if game_over and key == ord("r"):   # 다시 시작
            score, lives = 0, LIVES
            blue, white = False, False
            command = "준비! 두 손을 내리세요"
            message = ""
            deadline = time.time() + 3
            judging = False
            game_over = False

    cap.release()
    cv2.destroyAllWindows()


main()
