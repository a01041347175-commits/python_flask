import ipaddress
import threading
import time

from pathlib import Path

import cv2

from D54.app import STREAM_URL
from flask import Flask, Response, jsonify, render_template, request
from ultralytics import YOLO

app = Flask(__name__)
model = YOLO("yolo26n.pt")
model_lock = threading.Lock()

STREAM_URL = "http://{address}/stream"
RECORD_DIR = Path(__file__).parent / "recordings"
RECORD_FPS = 10
cameras = {}
hubs = {}
hubs_lock = threading.Lock()

def check_name(name) -> bool:
    return 1 <= len(name) <= 20 and name.isalnum()

def check_address(text) -> bool:
    text = text.partition("/")[0]
    host, colon, port = text.partition(":")
    try:
        ip = ipaddress.IPv4Address(host)
    except ValueError:
        return False
    if not ip.is_private:
        return False
    return port == "" or (port.isdigit() and int(port) <= 65535)

def read_camera(hub, url, name) -> None:
    capture = cv2.VideoCapture(url,cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    quiet_since = time.time()
    writer = None
    next_time = 0.0
    try:
        while capture.isOpened() and hub["alive"]:
            if hub["viewers"] > 0 or hub["recording"]:
                quiet_since = time.time()
            elif time.time() - quiet_since > 5:
                with hubs_lock:
                    if hub["viewers"] == 0 and not hub["recording"]:
                        hub["alive"] = False
                        break

            ok, frame = capture.read()
            if not ok:
                break
            if hub["recording"]:
                if writer is None:
                    RECORD_DIR.mkdir(exist_ok=True)
                    file_name = name = "-" + time.strftime("%H%M%S") + ".mp4"
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(RECORD_DIR / file_name), cv2.VideoWriter_fourcc(*"mp4v"), RECORD_FPS, (width, height))
                    hub["record_file"] = file_name
                    next_time = time.time()
                now = time.time()
                if now - next_time > 1:
                    next_time = now
                while now >=  next_time:
                    writer.write(frame)
                    next_time += 1 / RECORD_FPS
            elif writer is not None:
                writer.release()
                writer = None

            with model_lock:
                results = model(frame, verbose=False)
            result = results[0]
            preview = result.plot()
            encoded, buffer = cv2.imencode(".jpg", frame)
            if encoded:
                with hub["conditon"]:
                    hub["number"] += 1
                    hub["jpeg"] = buffer.tobytes()
                    hub["condition"].notify_all()

    finally:
        capture.release()
        if writer is not None:
            writer.release()
        with hub["condition"]:
            hub["alive"] = False
            hub["recording"] = False
            hub["conditon"].notify_all()

def get_hub(name) -> dict:
    with hubs_lock:
        hub =hubs.get(name)
        if hub is None or not hub["alive"]:
            hub = {"condition": threading.Condition(), "number": 0,
                   "jpeg": b"", "viewers": 0, "alive": True,
                   "recording": False, "record_file": ""}
            hubs[name] = hub
            address = cameras[name]
            if "/" in address:
                url = "http://" + address
            else:
                url = STREAM_URL.format(address=address)
            threading.Thread(target=read_camera, args=(hub, url, name), daemon=True).start()
        return hub

def watch(hub):
    with hubs_lock:
        hub["viewers"] += 1
    last_number = 0
    try:
        while True:
            with hub["condition"]:
                if hub["number"] == last_number and hub["alive"]:
                    hub["condition"].wait(timeout=10)
                number = hub["number"]
                jpeg = hub["jpeg"]
                alive = hub["alive"]

            if number == last_number:
                if not alive:
                    break
                continue
            last_number = number

            length = f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + length
                + b"\r\n"
                + jpeg
                + b"\r\n"
            )
    finally:
        with hubs_lock:
            hub["viewers"] -= 1

@app.route("/")
def home() -> str:
    return render_template("multi_rec.html")

@app.route("/api/cameras", methods=["GET"])
def list_cameras() -> Response:
    return jsonify(sorted(cameras))

@app.route("/api/cameras", methods=["POST"])
def add_camera() -> tuple:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    name = str(data.get("name", "")).strip()
    address = str(data.get("address", "")).strip()
    address = address.removeprefix("http://").rstrip("/")

    if not check_name(name):
        return jsonify(error="이름은 글자와 숫자만 1~20자입니다."), 400
    if not check_address(address):
        return jsonify(error="192.168.0.23 같은 내부(사설) IP만 등록합니다."), 400
    changed = cameras.get(name) != address
    cameras[name] = address
    if changed:
        with hubs_lock:
            old_hub = hubs.get(name, None)
            if old_hub is not None:
                old_hub["alive"] = False
    return jsonify(name=name, address=address), 201

@app.route("api/cameras/<name>", methods=["DELETE"])
def delete_camera(name) -> tuple:
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404
    del cameras[name]
    with hubs_lock:
        old_hub = hubs.pop(name, None)
        if old_hub is not None:
            old_hub["alive"] = False
    return jsonify(name=name), 200

@app.route("/api/records", methods=["GET"])
def list_records() -> Response:
    result = {}
    for name in cameras:
        hub = hubs.get(name)
        recording = hub is not None and hub["alive"] and hub["recording"]
        result[name] = {"recording": recording, "file": hub["record_file"] if hub else ""}
    return jsonify(result)

@app.route("/api/cameras/<name>/record", methods=["POST"])
def set_record(name) -> tuple:
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    hub = get_hub(name)
    hub["recording"] = data.get("on") is True
    return jsonify(name=name, recording=hub["recording"]), 200

@app.route("video/<name>")
def video(name):
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404

@app.route("/video/<name>")
def video(name):
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404

    return Response(
        watch(get_hub(name)),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)