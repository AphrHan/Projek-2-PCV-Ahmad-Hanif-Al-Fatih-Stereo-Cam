
import cv2
import os
from datetime import datetime


LEFT_CAMERA_ID = 1
RIGHT_CAMERA_ID = 2

WIDTH = 1280
HEIGHT = 720
FPS = 30

OUTPUT_DIR = "videos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "stereo_video.mp4"
)


left_cam = cv2.VideoCapture(LEFT_CAMERA_ID)
right_cam = cv2.VideoCapture(RIGHT_CAMERA_ID)

for cam in (left_cam, right_cam):
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cam.set(cv2.CAP_PROP_FPS, FPS)

if not left_cam.isOpened() or not right_cam.isOpened():
    print("Gagal membuka kamera!")

    left_cam.release()
    right_cam.release()
    raise SystemExit

print("Kedua kamera berhasil dibuka!")


fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_FILE,
    fourcc,
    FPS,
    (WIDTH * 2, HEIGHT)
)

if not writer.isOpened():
    print("Gagal membuat file video!")
    left_cam.release()
    right_cam.release()
    raise SystemExit

recording = False
frame_count = 0

print("\nKontrol:")
print("R = Mulai / berhenti merekam")
print("Q = Keluar")

while True:

    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if not ret_left or not ret_right:
        print("Gagal membaca frame!")
        break

    frame_left = cv2.resize(
        frame_left, (WIDTH, HEIGHT)
    )

    frame_right = cv2.resize(
        frame_right, (WIDTH, HEIGHT)
    )

    combined = cv2.hconcat([
        frame_left,
        frame_right
    ])

    status = "RECORDING" if recording else "PREVIEW"

    color = (0, 0, 255) if recording else (0, 255, 0)

    cv2.putText(
        combined,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Stereo Camera Recording", combined)

    if recording:
        writer.write(combined)
        frame_count += 1

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):

        recording = not recording

        if recording:
            print("Recording dimulai!")
        else:
            print("Recording dihentikan!")

    elif key == ord('q'):
        break

left_cam.release()
right_cam.release()
writer.release()

cv2.destroyAllWindows()

print("\nRecording selesai!")
print("Jumlah frame:", frame_count)
print("Video tersimpan:", OUTPUT_FILE)