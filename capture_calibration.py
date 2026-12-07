
import cv2
import os

LEFT_CAMERA_ID = 1
RIGHT_CAMERA_ID = 2

WIDTH = 1280
HEIGHT = 720

CHECKERBOARD = (9, 6)

# Folder penyimpanan
LEFT_DIR = "calibration/left"
RIGHT_DIR = "calibration/right"

os.makedirs(LEFT_DIR, exist_ok=True)
os.makedirs(RIGHT_DIR, exist_ok=True)

left_cam = cv2.VideoCapture(LEFT_CAMERA_ID)
right_cam = cv2.VideoCapture(RIGHT_CAMERA_ID)

left_cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
left_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

right_cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
right_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not left_cam.isOpened() or not right_cam.isOpened():
    print("Gagal membuka kamera!")
    print("Periksa CAMERA_ID atau koneksi kamera.")
    left_cam.release()
    right_cam.release()
    raise SystemExit

print("Kedua kamera berhasil dibuka!")

existing = [
    f for f in os.listdir(LEFT_DIR)
    if f.lower().endswith((".jpg", ".png"))
]

image_count = len(existing) + 1

while True:
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if not ret_left or not ret_right:
        print("Gagal membaca frame kamera!")
        break

    gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)

    found_left, corners_left = cv2.findChessboardCorners(
        gray_left, CHECKERBOARD, None
    )

    found_right, corners_right = cv2.findChessboardCorners(
        gray_right, CHECKERBOARD, None
    )

    display_left = frame_left.copy()
    display_right = frame_right.copy()

    if found_left:
        cv2.drawChessboardCorners(
            display_left, CHECKERBOARD, corners_left, found_left
        )

    if found_right:
        cv2.drawChessboardCorners(
            display_right, CHECKERBOARD, corners_right, found_right
        )

    combined = cv2.hconcat([display_left, display_right])

    status_left = "LEFT: DETECTED" if found_left else "LEFT: NOT FOUND"
    status_right = "RIGHT: DETECTED" if found_right else "RIGHT: NOT FOUND"

    cv2.putText(
        combined, status_left, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 255, 0) if found_left else (0, 0, 255), 2
    )

    cv2.putText(
        combined, status_right, (WIDTH + 20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 255, 0) if found_right else (0, 0, 255), 2
    )

    cv2.putText(
        combined, f"Saved pairs: {image_count - 1}",
        (20, 75), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 0), 2
    )

    cv2.putText(
        combined, "SPACE: Capture | Q: Quit",
        (20, 110), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.imshow("Stereo Calibration Capture", combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):

        if found_left and found_right:
            filename = f"{image_count:03d}.jpg"

            left_path = os.path.join(LEFT_DIR, filename)
            right_path = os.path.join(RIGHT_DIR, filename)

            cv2.imwrite(left_path, frame_left)
            cv2.imwrite(right_path, frame_right)

            print(f"Pasangan foto {filename} berhasil disimpan!")

            image_count += 1

        else:
            print("Chessboard belum terdeteksi di kedua kamera!")

    elif key == ord('q'):
        break

left_cam.release()
right_cam.release()
cv2.destroyAllWindows()

print("Capture selesai!")
