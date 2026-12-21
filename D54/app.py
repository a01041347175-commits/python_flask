import ipaddress

import cv2

from flask import Flask, Response, jsonify, render_template, request

app = Flask(__name__)

STREAM_URL = "http://{address}/stream"
cameras = {}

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
    return port == '' or (port.isdigit() and int(port) <= 65535)

def video_frame(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        encoded, buffer = cv2.imencode('.jpg', frame)
        if not encoded:
            break
        jpeg = buffer.tobytes()
        length = f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
        yield(
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            + length
            + b"\r\n"
            + jpeg
            + b"\r\n"
        )

@app.route("/")
def home() -> str:
    return render_template("pick.html")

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
        return jsonify(error="이름을 글자와 숫자만 1~20자 입니다."), 400
    if not check_address(address):
        return jsonify(error="192.168.0.23 같은 내부(사설) IP만 등록합니다."), 400

    cameras[name] = address
    return jsonify(name=name, address=address), 201

@app.route("/api/cameras/<name>", methods=["DELETE"])
def delete_camera(name) -> tuple:
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404
    del cameras[name]
    return jsonify(name=name), 200

@app.route("/video/<name>")
def video(name):
    if name not in cameras:
        return jsonify(error="등록되지 않은 카메라입니다."), 404

    address = cameras[name]
    if "/" in address:
        url = "http://" + address
    else:
        url = STREAM_URL.format(address=address)
    capture = cv2.VideoCapture(url)
    if not capture.isOpened():
        return jsonify(error="카메라를 열지 못했습니다."), 502

    response = Response(
        video_frame(capture),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.call_on_close(capture.release)
    return response

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)