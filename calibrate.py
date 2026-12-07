
import cv2
import numpy as np
import glob
import os

CHECKERBOARD = (9, 6)
SQUARE_SIZE = 25.0  # mm

IMAGE_SIZE = (1280, 720)  # width, height

LEFT_PATH = "calibration/left/*.jpg"
RIGHT_PATH = "calibration/right/*.jpg"

objp = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE

objpoints = []
imgpointsL = []
imgpointsR = []

left_images = sorted(glob.glob(LEFT_PATH))
right_images = sorted(glob.glob(RIGHT_PATH))

if len(left_images) != len(right_images):
    raise ValueError("Jumlah foto kiri dan kanan berbeda!")

criteria = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    30, 0.001
)

for fileL, fileR in zip(left_images, right_images):

    imgL = cv2.imread(fileL)
    imgR = cv2.imread(fileR)

    if imgL is None or imgR is None:
        continue

    if imgL.shape[:2] != (720, 1280):
        raise ValueError("Resolusi gambar kiri bukan 1280x720!")

    if imgR.shape[:2] != (720, 1280):
        raise ValueError("Resolusi gambar kanan bukan 1280x720!")

    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    retL, cornersL = cv2.findChessboardCorners(
        grayL, CHECKERBOARD, None
    )

    retR, cornersR = cv2.findChessboardCorners(
        grayR, CHECKERBOARD, None
    )

    if retL and retR:

        cornersL = cv2.cornerSubPix(
            grayL, cornersL, (11, 11),
            (-1, -1), criteria
        )

        cornersR = cv2.cornerSubPix(
            grayR, cornersR, (11, 11),
            (-1, -1), criteria
        )

        objpoints.append(objp.copy())
        imgpointsL.append(cornersL)
        imgpointsR.append(cornersR)

        print("Berhasil:", os.path.basename(fileL))

    else:
        print("Gagal mendeteksi:", os.path.basename(fileL))

if len(objpoints) < 10:
    raise ValueError(
        "Minimal 10 pasangan gambar valid diperlukan!"
    )

retL, K1, D1, _, _ = cv2.calibrateCamera(
    objpoints,
    imgpointsL,
    IMAGE_SIZE,
    None,
    None
)

retR, K2, D2, _, _ = cv2.calibrateCamera(
    objpoints,
    imgpointsR,
    IMAGE_SIZE,
    None,
    None
)

criteria_stereo = (
    cv2.TERM_CRITERIA_EPS +
    cv2.TERM_CRITERIA_MAX_ITER,
    100, 1e-5
)

flags = cv2.CALIB_FIX_INTRINSIC

retS, K1, D1, K2, D2, R, T, E, F = (
    cv2.stereoCalibrate(
        objpoints,
        imgpointsL,
        imgpointsR,
        K1, D1,
        K2, D2,
        IMAGE_SIZE,
        criteria=criteria_stereo,
        flags=flags
    )
)

R1, R2, P1, P2, Q, roi1, roi2 = (
    cv2.stereoRectify(
        K1, D1,
        K2, D2,
        IMAGE_SIZE,
        R, T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=1
    )
)

np.savez(
    "stereo_params.npz",
    K1=K1, D1=D1,
    K2=K2, D2=D2,
    R=R, T=T,
    R1=R1, R2=R2,
    P1=P1, P2=P2,
    Q=Q,
    image_size=np.array(IMAGE_SIZE)
)

print("\n========== HASIL KALIBRASI ==========")
print("Jumlah pasangan valid:", len(objpoints))
print("Error kamera kiri:", retL)
print("Error kamera kanan:", retR)
print("Error stereo:", retS)
print("Baseline:", np.linalg.norm(T), "mm")
print("Parameter berhasil disimpan!")

BASELINE_ACTUAL = 105.0  # mm

baseline = np.linalg.norm(T)

baseline_error = (
    abs(baseline - BASELINE_ACTUAL)
    / BASELINE_ACTUAL
) * 100

print("\n========== VALIDASI ==========")

print("Camera Matrix Left:\n", K1)
print("Camera Matrix Right:\n", K2)

print("Distortion Left:", D1.ravel())
print("Distortion Right:", D2.ravel())

print("Rotation Matrix:\n", R)
print("Translation:", T.ravel())

print("Focal length kiri:", K1[0, 0])
print("Focal length kanan:", K2[0, 0])
print("Focal length rectified:", P1[0, 0])

print(f"Baseline program: {baseline:.2f} mm")
print(f"Baseline asli: {BASELINE_ACTUAL:.2f} mm")
print(f"Error baseline: {baseline_error:.2f}%")

vertical_errors = []

for cornersL, cornersR in zip(imgpointsL, imgpointsR):

    rectL = cv2.undistortPoints(
        cornersL, K1, D1, R=R1, P=P1
    )

    rectR = cv2.undistortPoints(
        cornersR, K2, D2, R=R2, P=P2
    )

    error_y = np.abs(
        rectL[:, 0, 1] - rectR[:, 0, 1]
    )

    vertical_errors.extend(error_y)

print(
    f"Mean vertical error: "
    f"{np.mean(vertical_errors):.3f} px"
)

print(
    f"Max vertical error: "
    f"{np.max(vertical_errors):.3f} px"
)

if P2[0, 3] > 0:
    print("Disparity direction: NEGATIVE")
else:
    print("Disparity direction: POSITIVE")

print("========== SELESAI ==========")
