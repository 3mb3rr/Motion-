"""
Motion+ : Robust 3D Motion Tracking using Depth Estimation in a Single Camera Setup
Implementation of the paper pipeline end to end.

Dependencies
  pip install opencv-python numpy

Notes
  This script supports two depth modes described in the paper:
    1) Area scaling depth: D = Cd / sqrt(Ap) where Cd = Dref * sqrt(Aref)
    2) Radius geometry depth: D = fx * d_real / (2 * R_pixels)

  Pick DEPTH_MODE = "area" or "radius" below.

Controls
  q            quit
  c            capture calibration sample (for area mode Cd)
  s            toggle video recording (optional)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List
import csv
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class PoseZYX:
    # Camera pose in global frame
    # Translation in same units as you want global coordinates in
    tx: float
    ty: float
    tz: float
    # Euler angles in radians, ZYX convention
    roll_x: float
    pitch_y: float
    yaw_z: float


@dataclass
class Detection:
    contour: np.ndarray
    center_uv: Tuple[float, float]
    radius_px: float
    area_px: float
    residual_error: float
    fill_ratio: float
    score: float


def rotation_matrix_zyx(roll_x: float, pitch_y: float, yaw_z: float) -> np.ndarray:
    """
    ZYX convention:
      R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    cx = math.cos(roll_x)
    sx = math.sin(roll_x)
    cy = math.cos(pitch_y)
    sy = math.sin(pitch_y)
    cz = math.cos(yaw_z)
    sz = math.sin(yaw_z)

    rx = np.array([[1, 0, 0],
                   [0, cx, -sx],
                   [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy],
                   [0, 1, 0],
                   [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0],
                   [sz, cz, 0],
                   [0, 0, 1]], dtype=np.float64)

    return rz @ ry @ rx


def fit_circle_least_squares(contour: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """
    Algebraic circle fit using linear least squares on:
      x^2 + y^2 + D x + E y + F = 0
    Recover:
      a = -D/2, b = -E/2, R = sqrt(a^2 + b^2 - F)
    Returns (a, b, R) in pixel units.
    """
    if contour is None or len(contour) < 6:
        return None

    pts = contour.reshape(-1, 2).astype(np.float64)
    x = pts[:, 0]
    y = pts[:, 1]

    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)

    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None

    D, E, F = sol.tolist()

    a = -D / 2.0
    b0 = -E / 2.0
    r_sq = a * a + b0 * b0 - F
    if r_sq <= 1e-9:
        return None

    R = float(math.sqrt(r_sq))
    return float(a), float(b0), R


def circle_residual_error(contour: np.ndarray, a: float, b: float, R: float) -> float:
    pts = contour.reshape(-1, 2).astype(np.float64)
    dx = pts[:, 0] - a
    dy = pts[:, 1] - b
    radii = np.sqrt(dx * dx + dy * dy)
    err = radii - R
    return float(np.mean(err * err))


def contour_centroid(contour: np.ndarray) -> Tuple[float, float]:
    M = cv2.moments(contour)
    if abs(M["m00"]) < 1e-9:
        pts = contour.reshape(-1, 2).astype(np.float64)
        return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    return float(cx), float(cy)


def preprocess_for_marker(gray: np.ndarray,
                          adaptive_block: int,
                          adaptive_c: int,
                          sobel_ksize: int,
                          morph_ksize: int,
                          morph_open_iters: int,
                          morph_close_iters: int) -> np.ndarray:
    """
    Implements paper steps:
      Adaptive Gaussian thresholding
      Sobel gradient enhancement
      Morphological open then close with elliptical kernel
    Returns cleaned binary mask suitable for contour extraction.
    """
    block = adaptive_block if adaptive_block % 2 == 1 else adaptive_block + 1
    block = max(block, 3)

    thr = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block, adaptive_c
    )

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
    mag = cv2.magnitude(gx, gy)
    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    edge_bin = cv2.threshold(mag_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    combined = cv2.bitwise_and(thr, edge_bin)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_ksize, morph_ksize))

    opened = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k, iterations=morph_open_iters)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k, iterations=morph_close_iters)

    return closed


def detect_best_circle(mask: np.ndarray,
                       alpha: float,
                       area_min: float,
                       area_max: float) -> Optional[Detection]:
    """
    Paper contour extraction and proposed scoring:
      Score = FillRatio * exp(-alpha * ResidualError)
      FillRatio = Ac / (pi * R^2)
    Chooses contour with maximum score.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best: Optional[Detection] = None

    for c in contours:
        area = float(cv2.contourArea(c))
        if area < area_min or area > area_max:
            continue

        fit = fit_circle_least_squares(c)
        if fit is None:
            continue

        a, b, R = fit
        if R <= 1e-6:
            continue

        residual = circle_residual_error(c, a, b, R)
        fill = float(area / (math.pi * R * R))
        fill = max(0.0, min(fill, 2.0))

        score = float(fill * math.exp(-alpha * residual))

        u, v = contour_centroid(c)

        det = Detection(
            contour=c,
            center_uv=(u, v),
            radius_px=float(R),
            area_px=area,
            residual_error=residual,
            fill_ratio=fill,
            score=score
        )

        if best is None or det.score > best.score:
            best = det

    return best


def depth_from_area(area_px: float, Cd: float) -> float:
    if area_px <= 1e-9:
        return float("nan")
    return float(Cd / math.sqrt(area_px))


def depth_from_radius(radius_px: float, fx: float, d_real: float) -> float:
    if radius_px <= 1e-9:
        return float("nan")
    return float((fx * d_real) / (2.0 * radius_px))


def backproject_to_camera(u: float, v: float, D: float, K: Intrinsics) -> np.ndarray:
    X = (u - K.cx) * D / K.fx
    Y = (v - K.cy) * D / K.fy
    Z = D
    return np.array([X, Y, Z], dtype=np.float64)


def camera_to_global(Pc: np.ndarray, cam_pose: PoseZYX) -> np.ndarray:
    R = rotation_matrix_zyx(cam_pose.roll_x, cam_pose.pitch_y, cam_pose.yaw_z)
    T = np.array([cam_pose.tx, cam_pose.ty, cam_pose.tz], dtype=np.float64)
    return R @ Pc + T


def draw_overlay(frame: np.ndarray,
                 det: Optional[Detection],
                 D: Optional[float],
                 Pc: Optional[np.ndarray],
                 Pg: Optional[np.ndarray],
                 depth_mode: str,
                 Cd: Optional[float],
                 recording: bool,
                 fps: float) -> None:
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    if det is not None:
        cv2.drawContours(frame, [det.contour], -1, (0, 255, 0), 2)
        u, v = det.center_uv
        cv2.circle(frame, (int(round(u)), int(round(v))), 4, (0, 255, 255), -1)
        cv2.circle(frame, (int(round(u)), int(round(v))), int(round(det.radius_px)), (255, 0, 0), 2)

    y0 = 28
    dy = 28
    scale = 0.7
    thickness = 2

    lines: List[str] = []
    lines.append(f"mode: {depth_mode}")
    if depth_mode == "area":
        lines.append(f"Cd: {Cd:.6f}" if Cd is not None else "Cd: not calibrated (press c)")
    if det is None:
        lines.append("marker: none")
    else:
        lines.append(f"score: {det.score:.6f}")
        lines.append(f"fill: {det.fill_ratio:.3f}  resid: {det.residual_error:.6f}")
        lines.append(f"area(px): {det.area_px:.1f}  R(px): {det.radius_px:.2f}")
        if D is not None and np.isfinite(D):
            lines.append(f"depth D: {D:.4f}")
        if Pc is not None:
            lines.append(f"Pc: [{Pc[0]:.4f}, {Pc[1]:.4f}, {Pc[2]:.4f}]")
        if Pg is not None:
            lines.append(f"Pg: [{Pg[0]:.4f}, {Pg[1]:.4f}, {Pg[2]:.4f}]")

    lines.append(f"fps: {fps:.1f}")
    lines.append(f"rec: {'on' if recording else 'off'}")

    for i, text in enumerate(lines):
        y = y0 + i * dy
        cv2.putText(frame, text, (14, y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
        cv2.putText(frame, text, (14, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def main() -> None:
    DEPTH_MODE = "radius"  # "area" or "radius"

    CAMERA_INDEX = 0
    FRAME_W = 1280
    FRAME_H = 720

    K = Intrinsics(
        fx=720.0,
        fy=720.0,
        cx=FRAME_W / 2.0,
        cy=FRAME_H / 2.0
    )

    d_real = 0.05  # 5 cm marker diameter, in meters if you want meters output

    alpha = 25.0

    area_min = 150.0
    area_max = 300000.0

    adaptive_block = 11
    adaptive_c = 4
    sobel_ksize = 3
    morph_ksize = 5
    morph_open_iters = 1
    morph_close_iters = 2

    cam_pose_global = PoseZYX(
        tx=0.0, ty=0.0, tz=0.0,
        roll_x=0.0, pitch_y=0.0, yaw_z=0.0
    )
    APPLY_GLOBAL_TRANSFORM = False

    Cd: Optional[float] = None
    Dref_for_calib = 1.0  # same units as you want D from area mode

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Try CAMERA_INDEX = 1 or 2.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    writer: Optional[cv2.VideoWriter] = None
    recording = False

    last_t = time.time()
    fps = 0.0

    print("Motion+ running")
    print("Keys: q quit, c calibrate Cd (area mode), s record toggle")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()
        dt = now - last_t
        last_t = now
        if dt > 1e-6:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        mask = preprocess_for_marker(
            gray=gray,
            adaptive_block=adaptive_block,
            adaptive_c=adaptive_c,
            sobel_ksize=sobel_ksize,
            morph_ksize=morph_ksize,
            morph_open_iters=morph_open_iters,
            morph_close_iters=morph_close_iters
        )

        det = detect_best_circle(
            mask=mask,
            alpha=alpha,
            area_min=area_min,
            area_max=area_max
        )

        D: Optional[float] = None
        Pc: Optional[np.ndarray] = None
        Pg: Optional[np.ndarray] = None

        if det is not None:
            if DEPTH_MODE == "area":
                if Cd is not None:
                    D = depth_from_area(det.area_px, Cd)
            else:
                D = depth_from_radius(det.radius_px, K.fx, d_real)

            if D is not None and np.isfinite(D):
                u, v = det.center_uv
                Pc = backproject_to_camera(u, v, D, K)

                if APPLY_GLOBAL_TRANSFORM:
                    Pg = camera_to_global(Pc, cam_pose_global)

        overlay = frame.copy()
        draw_overlay(
            frame=overlay,
            det=det,
            D=D,
            Pc=Pc,
            Pg=Pg,
            depth_mode=DEPTH_MODE,
            Cd=Cd,
            recording=recording,
            fps=fps
        )

        cv2.imshow("Motion+ overlay", overlay)
        cv2.imshow("Motion+ mask", mask)

        if recording:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter("motion_plus_output.mp4", fourcc, 30.0, (overlay.shape[1], overlay.shape[0]))
            writer.write(overlay)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("s"):
            recording = not recording
            if not recording and writer is not None:
                writer.release()
                writer = None

        if key == ord("c"):
            if DEPTH_MODE != "area":
                print("Calibration used only for area depth mode. Switch DEPTH_MODE to 'area' to use Cd.")
            else:
                if det is None:
                    print("No marker detected. Aim marker and press c again.")
                else:
                    Aref = det.area_px
                    Cd = float(Dref_for_calib * math.sqrt(Aref))
                    print(f"Calibrated Cd = {Cd:.6f} using Dref={Dref_for_calib} and Aref={Aref:.2f} px")

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
class CSVLogger:
    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        self.file = open(self.filepath, "w", newline="")
        self.writer = csv.writer(self.file)

        self.writer.writerow([
            "timestamp_s",
            "frame_idx",
            "u_px", "v_px",
            "radius_px",
            "area_px",
            "fill_ratio",
            "residual_error",
            "score",
            "depth_D",
            "Xc", "Yc", "Zc",
            "Xg", "Yg", "Zg"
        ])

    def log(self,
            timestamp: float,
            frame_idx: int,
            det: Optional[Detection],
            D: Optional[float],
            Pc: Optional[np.ndarray],
            Pg: Optional[np.ndarray]):

        if det is None:
            row = [timestamp, frame_idx] + [np.nan] * 14
        else:
            u, v = det.center_uv
            row = [
                timestamp,
                frame_idx,
                u,
                v,
                det.radius_px,
                det.area_px,
                det.fill_ratio,
                det.residual_error,
                det.score,
                D if D is not None else np.nan,
                Pc[0] if Pc is not None else np.nan,
                Pc[1] if Pc is not None else np.nan,
                Pc[2] if Pc is not None else np.nan,
                Pg[0] if Pg is not None else np.nan,
                Pg[1] if Pg is not None else np.nan,
                Pg[2] if Pg is not None else np.nan
            ]

        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()
