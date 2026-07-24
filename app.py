import cv2
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from flask import Flask, render_template, Response

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Hand Model
hand_model_path = os.path.join(BASE_DIR, 'hand_landmarker.task')

hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=hand_model_path
    ),
    num_hands=2
)

hand_detector = vision.HandLandmarker.create_from_options(hand_options)

# Face Model
face_model_path = os.path.join(BASE_DIR, 'face_landmarker.task')

face_options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=face_model_path
    ),
    num_faces=2
)

face_detector = vision.FaceLandmarker.create_from_options(face_options)


def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()

        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        hand_result = hand_detector.detect(mp_image)
        face_result = face_detector.detect(mp_image)

        h, w, c = frame.shape

        # Draw face landmarks
        if face_result.face_landmarks:
            for face in face_result.face_landmarks:
                for lm in face:
                    x = int(lm.x * w)
                    y = int(lm.y * h)

                    cv2.circle(
                        frame,
                        (x, y),
                        1,
                        (0, 255, 0),
                        -1
                    )

        # Draw hand landmarks
        if hand_result.hand_landmarks:
            for hand in hand_result.hand_landmarks:
                for lm in hand:
                    x = int(lm.x * w)
                    y = int(lm.y * h)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (255, 0, 0),
                        -1
                    )

        ret, buffer = cv2.imencode('.jpg', frame)

        frame_bytes = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame_bytes +
            b'\r\n'
        )


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == '__main__':
    app.run(debug=True)