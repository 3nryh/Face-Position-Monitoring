"""
Face-Position Monitoring for Webcam Exam Supervision (Flask + OpenCV DNN).

Normal use:  python face_detector.py   (open http://127.0.0.1:5000)
Eval mode:   python face_detector.py --eval author --lighting normal --seating desk
             then python analyze_results.py

Eval mode logs only timestamps and numbers (no frames) to logs/.
Tolerance modes: fixed (tau px) or normalised (fraction of face width).
"""

import argparse
import csv
import hashlib
import math
import os
import platform
import random
import secrets
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

try:
    import psutil
except ImportError:  # psutil is only needed for CPU / memory figures in eval mode
    psutil = None

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# Parameters  (these are exactly the values in Table I of the manuscript)
# --------------------------------------------------------------------------
CAMERA_INDEX = 0                       # Webcam device: default (index 0)
FRAME_SIZE = (300, 300)                # Processed frame size
MEAN_VALUES = (104.0, 177.0, 123.0)    # Detector input mean subtraction
CONF_THRESHOLD = 0.5                   # Detection confidence threshold
CALIBRATION_SECONDS = 5                # Classic calibration ("Hold") period
TOLERANCE_PX = 30                      # Fixed horizontal tolerance tau (10 % of 300 px)
TOLERANCE_FRAC = 0.10                  # Normalised tolerance: fraction of face width
ABSENT_DEBOUNCE = 8                    # Consecutive missed frames before "absent" warning (~0.27 s at ~30 FPS; tolerates turns)
DX_SMOOTH = 3                          # Moving-average window for dx (jitter suppression)
WARNING_LIMIT = 3                      # Session ends when W >= 3
MESSAGE_MS = 2000                      # Warning display time (2 s)
PAUSE_S = 1                            # Extra pause after a message (1 s): detector is blind here
EXIT_KEY = ord("q")                    # Exit key
WINDOW = "Face Detector"
CALIBRATION_DISPLAY = 480              # size of the centred calibration window
MONITOR_DISPLAY = 300                    # size of the corner monitoring window (native, no upscale)
FLUSH_FRAMES = 5                       # Drop stale buffered frames after the pause
BLIND_PERIOD_S = MESSAGE_MS / 1000.0 + PAUSE_S  # 3 s blind period per warning

FONT = cv2.FONT_HERSHEY_SIMPLEX
RED = (0, 0, 255)
WHITE = (255, 255, 255)

# --------------------------------------------------------------------------
# Guided calibration screen (Section III-F)
# Stage 1 POSITION: dotted face guide, hold still 6 s -> reference box.
# Stage 2 MOVEMENT: move left / right / up / down and return (tracking check).
# Stage 3 VERIFY:   return to reference and hold 3 s (re-check the capture).
# The preview is mirrored (selfie view) so 'left' is the candidate's own left.
# --------------------------------------------------------------------------
AA = cv2.LINE_AA

CYAN = (255, 210, 60)      # BGR
GREEN = (90, 200, 70)
AMBER = (0, 175, 255)
CAL_RED = (60, 60, 235)
GREY = (170, 170, 170)

STEPS = ["left", "right", "up", "down"]


class GuidedCalibration:
    # ---- tunables (processing-frame pixels / seconds) ----------------------
    TARGET = (150, 140)                         # where the face should sit
    POS_TOL = (25, 28)                          # allowed offset while positioning (x, y)
    FACE_W = (50, 180)                          # acceptable face-box width
    HOLD_S = 6.0                                # position hold
    POSITION_TIMEOUT_S = 60                     # give up if positioning never succeeds
    TOUR_MIN = {"left": 35, "right": 35, "up": 18, "down": 18}   # vertical needs less
    STEP_TIMEOUT_S = 18                         # never trap the candidate in one step
    STEP_HOLD_S = 0.8                           # hold the turn briefly
    RETURN_TOL = 18
    RETURN_HOLD_S = 0.8                         # hold at centre briefly
    FLASH_S = 0.8
    FINISH_S = 1.5
    ABSENT_GRACE_S = 3.5                        # tolerate brief face loss during a turn
    VERIFY_HOLD_S = 3.0                         # re-check: hold at reference for 3 s
    VERIFY_TOL = 22                             # allowed offset from reference during verify
    VERIFY_TIMEOUT_S = 25                       # give up if verification never succeeds

    def __init__(self, tolerance=30, frame_size=300, display_size=480, log=None,
                 tolerance_mode="fixed", tolerance_frac=0.10):
        self.tol = tolerance
        self.tolerance_mode = tolerance_mode   # "fixed" or "normalised"
        self.tolerance_frac = tolerance_frac   # used when mode == "normalised"
        self.F = frame_size
        self.D = display_size
        self.s = display_size / float(frame_size)
        self.log = log or (lambda event, detail="": None)

        self.stage = "position"
        self.reference = None
        self._t_start = None
        self._hold_start = None
        self._boxes = []
        self.step_idx = 0
        self.step_phase = "move"
        self._step_t0 = None
        self._ok_since = None
        self._flash_until = 0.0
        self._finish_t0 = None
        self._done = [False] * len(STEPS)
        self._absent_since = None         # when the face was last lost during a step

    # ------------------------------------------------------------------ API
    def update(self, frame, faces, now):
        """Return (display_image, status) with status in {None, 'done', 'failed'}."""
        if self._t_start is None:
            self._t_start = now
            self._step_t0 = now
        disp = cv2.flip(cv2.resize(frame, (self.D, self.D), interpolation=cv2.INTER_LINEAR), 1)
        status = None

        if self.stage == "position":
            status = self._position(disp, faces, now)
        elif self.stage == "tour":
            self._tour(disp, faces, now)
        elif self.stage == "verify":
            status = self._verify(disp, faces, now)
        elif self.stage == "finish":
            self._finish(disp, now)
            if now - self._finish_t0 >= self.FINISH_S:
                status = "done"
        return disp, status

    # ------------------------------------------------------------ geometry
    @staticmethod
    def _centre(box):
        return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0

    def _to_disp(self, cx, cy):
        """Processing-frame point -> mirrored display pixel."""
        return int((self.F - cx) * self.s), int(cy * self.s)

    # --------------------------------------------------------------- stage 1
    def _position(self, disp, faces, now):
        T, tol = self.TARGET, self.POS_TOL
        good, msg = False, "Look at the camera"
        if len(faces) > 1:
            msg = "Only one person should be in view"
        elif len(faces) == 1:
            x1, y1, x2, y2 = faces[0]
            cx, cy = self._centre(faces[0])
            w = x2 - x1
            dcx = self.F - cx                           # mirrored x
            if w < self.FACE_W[0]:
                msg = "Move closer"
            elif w > self.FACE_W[1]:
                msg = "Move back a little"
            elif dcx - T[0] > tol[0]:
                msg = "Move to your left"
            elif dcx - T[0] < -tol[0]:
                msg = "Move to your right"
            elif cy - T[1] > tol[1]:
                msg = "Raise your head slightly"
            elif cy - T[1] < -tol[1]:
                msg = "Lower your head slightly"
            else:
                good = True

        progress = 0.0
        if good:
            if self._hold_start is None:
                self._hold_start, self._boxes = now, []
            self._boxes.append(faces[0])
            progress = min((now - self._hold_start) / self.HOLD_S, 1.0)
            remain = max(0.0, self.HOLD_S - (now - self._hold_start))
            msg = f"Perfect - hold still... {remain:.1f}s"
            if progress >= 1.0:
                m = np.mean(np.array(self._boxes, dtype=float), axis=0)
                self.reference = tuple(float(v) for v in m)
                self.log("calib_position_ok", str(tuple(round(v, 1) for v in self.reference)))
                self.stage, self._step_t0, self._ok_since = "tour", now, None
        else:
            self._hold_start = None

        self._draw_position(disp, faces, now, good, progress, msg)
        if now - self._t_start > self.POSITION_TIMEOUT_S and self.stage == "position":
            self.log("calib_failed", "position_timeout")
            return "failed"
        return None

    def _draw_position(self, disp, faces, now, good, progress, msg):
        c = (int(self.T_disp()[0]), int(self.T_disp()[1]))
        rx, ry = int(52 * self.s), int(72 * self.s)
        # dim everything outside the guide so the eye goes to the oval
        mask = np.zeros(disp.shape[:2], np.uint8)
        cv2.ellipse(mask, c, (rx, ry), 0, 0, 360, 255, -1)
        disp[:] = np.where(mask[..., None] > 0, disp, (disp * 0.35).astype(np.uint8))

        colour = GREEN if good else (CYAN if faces else AMBER)
        pulse = 2 + int(1.2 * (0.5 + 0.5 * math.sin(now * 4.0)))
        self._dotted_ellipse(disp, c, (rx, ry), now * 0.7, 56, colour, pulse)
        # dotted face template: eyes, nose, mouth
        for sx in (-1, 1):
            self._dotted_ellipse(disp, (c[0] + int(sx * 0.38 * rx), c[1] - int(0.2 * ry)),
                                 (int(0.15 * rx), int(0.07 * ry)), 0, 10, colour, 2)
        for k in range(3):
            cv2.circle(disp, (c[0], c[1] + int((0.0 + 0.1 * k) * ry)), 2, colour, -1, AA)
        for a in np.linspace(math.radians(30), math.radians(150), 9):
            cv2.circle(disp, (c[0] + int(0.3 * rx * math.cos(a)), c[1] + int((0.45 + 0.12 * math.sin(a)) * ry)),
                       2, colour, -1, AA)
        if progress > 0:                                            # progress ring while holding
            cv2.ellipse(disp, c, (rx + 14, ry + 14), 0, -90, -90 + 360 * progress, GREEN, 4, AA)
        if len(faces) == 1:                                         # live tracking dot
            fx, fy = self._to_disp(*self._centre(faces[0]))
            cv2.circle(disp, (fx, fy), 6, colour, -1, AA)
            cv2.circle(disp, (fx, fy), 11, colour, 1, AA)
        self._bars(disp, "Step 1 of 3  -  Position & hold 6 s", msg, colour)

    def T_disp(self):
        return self.TARGET[0] * self.s, self.TARGET[1] * self.s

    # --------------------------------------------------------------- stage 2
    def _tour(self, disp, faces, now, _again=False):
        if self.stage != "tour":
            return
        if self.step_idx >= len(STEPS):
            # safety: should have transitioned to verify already
            self.stage, self._verify_t0, self._verify_hold = "verify", now, None
            return
        before = (self.step_idx, self.step_phase)
        name = STEPS[self.step_idx]
        face = faces[0] if len(faces) == 1 else None
        rcx, rcy = self._centre(self.reference)
        ddx = ddy = None
        msg = f"Slowly move your head {name.upper()}"

        if face is None:
            # Brief loss during a turn is normal; only fail if it persists.
            if self._absent_since is None:
                self._absent_since = now
            if now - self._absent_since < self.ABSENT_GRACE_S:
                msg = "Hold that turn..."
            else:
                msg = "Face lost - come back to the centre"
                self._ok_since = None
                self._absent_since = None
        else:
            self._absent_since = None
            cx, cy = self._centre(face)
            # Work in MIRRORED DISPLAY space (what the user sees):
            #   display_x = F - cx   (0..F, left..right as seen on screen)
            #   display_y = cy       (0..F, top..bottom)
            # The reference is also converted to display space.
            dcx = self.F - cx
            dcy = cy
            rcx_d = self.F - rcx
            rcy_d = rcy
            ddx, ddy = dcx - rcx_d, dcy - rcy_d     # +x right, +y down on screen
            if self.step_phase == "move":
                need = self.TOUR_MIN[name]
                reached = {"left": ddx <= -need, "right": ddx >= need,
                           "up": ddy <= -need, "down": ddy >= need}[name]
                if reached:
                    self._ok_since = self._ok_since or now
                    if now - self._ok_since >= self.STEP_HOLD_S:
                        self._done[self.step_idx] = True
                        self.log("calib_step", f"{name}:ok")
                        self.step_phase, self._step_t0 = "return", now
                        self._flash_until, self._ok_since = now + self.FLASH_S, None
                else:
                    self._ok_since = None
            else:
                msg = "Good!  Now return to the centre"
                if abs(ddx) <= self.RETURN_TOL and abs(ddy) <= self.RETURN_TOL:
                    self._ok_since = self._ok_since or now
                    if now - self._ok_since >= self.RETURN_HOLD_S:
                        self._next_step(now)
                else:
                    self._ok_since = None

        if self.stage == "tour" and now - self._step_t0 > self.STEP_TIMEOUT_S:
            self.log("calib_step", f"{name}:skipped_{self.step_phase}")
            self._next_step(now)

        if (self.step_idx, self.step_phase) != before and not _again:
            # the step just changed: draw the NEW state this frame (no stale text / arrows)
            if self.stage == "finish":
                return self._finish(disp, now)
            return self._tour(disp, faces, now, _again=True)

        if self.stage == "tour":
            self._draw_tour(disp, face, now, name, ddx, msg)

    def _next_step(self, now):
        self.step_idx += 1
        self.step_phase, self._step_t0, self._ok_since = "move", now, None
        if self.step_idx >= len(STEPS):
            # tour done -> verification stage (re-check the captured reference)
            self.stage, self._verify_t0, self._verify_hold = "verify", now, None
            self._absent_since = None

    def _draw_tour(self, disp, face, now, name, ddx, msg):
        H = self.D
        rcx, rcy = self._centre(self.reference)
        rx_d, ry_d = self._to_disp(rcx, rcy)
        flash = now < self._flash_until
        moving = self.step_phase == "move"

        if name in ("left", "right"):                              # tolerance lines
            for sign in (-1, 1):
                x = int(rx_d + sign * self.tol * self.s)
                crossed = ddx is not None and abs(ddx) > self.tol and \
                    ((ddx > 0) == (sign > 0))
                self._dashed_vline(disp, x, CAL_RED if crossed else WHITE, now)

        cv2.circle(disp, (rx_d, ry_d), 14, GREY, 1, AA)           # reference marker
        cv2.drawMarker(disp, (rx_d, ry_d), GREY, cv2.MARKER_CROSS, 10, 1, AA)
        if face is not None:
            fx, fy = self._to_disp(*self._centre(face))
            cv2.circle(disp, (fx, fy), 7, GREEN if flash else CYAN, -1, AA)
            cv2.circle(disp, (fx, fy), 13, GREEN if flash else CYAN, 1, AA)

        if moving:
            self._chevrons(disp, name, now)
        colour = GREEN if (flash or not moving) else CYAN
        top = f"Step 2 of 3  -  Movement check ({min(self.step_idx + 1, 4)}/4)"
        self._bars(disp, top, msg, colour)
        if moving and name in ("left", "right"):
            strip = disp[46:78]
            strip[:] = (strip * 0.45).astype(np.uint8)
            self._centered_text(disp, "During the exam, crossing a line gives a warning", 67, 0.5, WHITE)
        for i, done in enumerate(self._done):                      # progress dots, top-right
            cv2.circle(disp, (H - 22 - 18 * (3 - i), 22), 5, GREEN if done else GREY, -1 if done else 1, AA)

    def _chevrons(self, disp, name, now):
        vec = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[name]
        mid = self.D // 2
        base = {"left": (70, mid), "right": (self.D - 70, mid),
                "up": (mid, 100), "down": (mid, self.D - 110)}[name]
        for k in range(3):
            ph = ((now * 1.6) + k / 3.0) % 1.0                    # 0..1 travelling along the arrow
            alpha = math.sin(math.pi * ph)
            off = (ph - 0.5) * 70
            px, py = base[0] + vec[0] * off, base[1] + vec[1] * off
            perp = (-vec[1], vec[0])
            tip = (px + vec[0] * 16, py + vec[1] * 16)
            a = (px - vec[0] * 8 + perp[0] * 18, py - vec[1] * 8 + perp[1] * 18)
            b = (px - vec[0] * 8 - perp[0] * 18, py - vec[1] * 8 - perp[1] * 18)
            col = tuple(int(255 * alpha * c / 255) for c in CYAN)
            cv2.polylines(disp, [np.array([a, tip, b], np.int32)], False, col, 3, AA)

    # ----------------------------------------------------------- stage 3: verify
    def _verify(self, disp, faces, now):
        """Re-check that the candidate can return to the captured reference and hold."""
        rcx, rcy = self._centre(self.reference)
        rcx_d, rcy_d = self.F - rcx, rcy          # reference in mirrored display space
        good, msg = False, "Return to the centre and hold still"
        if len(faces) > 1:
            msg = "Only one person should be in view"
        elif len(faces) == 1:
            cx, cy = self._centre(faces[0])
            dcx, dcy = self.F - cx, cy               # mirrored display space
            off = math.hypot(dcx - rcx_d, dcy - rcy_d)
            if off <= self.VERIFY_TOL:
                good = True
                msg = "Good - hold..."
            else:
                msg = "Move back to the centre"
        else:
            if self._absent_since is None:
                self._absent_since = now
            if now - self._absent_since < self.ABSENT_GRACE_S:
                msg = "Come back to the centre..."
            else:
                msg = "Face lost - come back to the centre"
                self._verify_hold = None

        progress = 0.0
        if good:
            if self._verify_hold is None:
                self._verify_hold = now
            progress = min((now - self._verify_hold) / self.VERIFY_HOLD_S, 1.0)
            if progress >= 1.0:
                self.log("calib_verify_ok", str(tuple(round(v, 1) for v in self.reference)))
                self.stage, self._finish_t0 = "finish", now
                return None
        else:
            self._verify_hold = None

        # draw
        c = (int(rcx_d * self.s), int(rcy_d * self.s))
        colour = GREEN if good else (CYAN if faces else AMBER)
        cv2.circle(disp, c, 14, GREY, 1, AA)
        cv2.drawMarker(disp, c, GREY, cv2.MARKER_CROSS, 10, 1, AA)
        if len(faces) == 1:
            fx, fy = self._to_disp(*self._centre(faces[0]))
            cv2.circle(disp, (fx, fy), 7, colour, -1, AA)
            cv2.circle(disp, (fx, fy), 13, colour, 1, AA)
        if progress > 0:
            cv2.ellipse(disp, c, (28, 28), 0, -90, -90 + 360 * progress, GREEN, 4, AA)
        self._bars(disp, "Step 3 of 3  -  Verify position", msg, colour)

        if now - self._verify_t0 > self.VERIFY_TIMEOUT_S and self.stage == "verify":
            self.log("calib_verify_failed", "timeout")
            return "failed"
        return None

    # --------------------------------------------------------------- stage 4
    def _finish(self, disp, now):
        c = (self.D // 2, self.D // 2)
        disp[:] = (disp * 0.35).astype(np.uint8)
        t = min((now - self._finish_t0) / 0.5, 1.0)
        r = int(60 * t)
        cv2.circle(disp, c, r, GREEN, 4, AA)
        if t >= 1.0:
            cv2.polylines(disp, [np.array([(c[0] - 26, c[1]), (c[0] - 8, c[1] + 20), (c[0] + 28, c[1] - 20)],
                                          np.int32)], False, GREEN, 6, AA)
        self._bars(disp, "Calibration complete", "All set - starting your exam...", GREEN)

    # ---------------------------------------------------------- draw helpers
    @staticmethod
    def _dotted_ellipse(img, c, axes, phase, n, colour, r):
        for k in range(n):
            a = 2 * math.pi * k / n + phase
            cv2.circle(img, (int(c[0] + axes[0] * math.cos(a)), int(c[1] + axes[1] * math.sin(a))),
                       r, colour, -1, AA)

    def _dashed_vline(self, img, x, colour, now):
        off = int(now * 30) % 16
        for y in range(-off, self.D, 16):
            cv2.line(img, (x, max(y, 0)), (x, min(y + 8, self.D)), colour, 2, AA)

    def _centered_text(self, img, text, y, scale, colour, thick=1):
        (w, _), _ = cv2.getTextSize(text, FONT, scale, thick)
        cv2.putText(img, text, ((self.D - w) // 2, y), FONT, scale, colour, thick, AA)

    def _bars(self, img, top, bottom, colour):
        H = self.D
        for y0, y1 in ((0, 44), (H - 58, H)):
            roi = img[y0:y1]
            roi[:] = (roi * 0.35).astype(np.uint8)
        self._centered_text(img, top, 29, 0.6, WHITE, 1)
        self._centered_text(img, bottom, H - 22, 0.75, colour, 2)


# --------------------------------------------------------------------------
# Evaluation protocol (only used with --eval)
# --------------------------------------------------------------------------
REST_S = 4       # participant returns to the centre; NOT scored
ACTION_S = 7     # scored window in which the cued action is performed

# condition -> (on-screen instruction <= ~28 chars, should a warning be raised?)
CONDITIONS = {
    "sit_still":   ("Sit still, look at screen", False),
    "look_down":   ("Look down at keys and type", False),
    "shift_left":  ("Lean to YOUR LEFT", True),
    "shift_right": ("Lean to YOUR RIGHT", True),
    "turn_left":   ("Turn head to YOUR LEFT", True),
    "turn_right":  ("Turn head to YOUR RIGHT", True),
    "leave_frame": ("Turn fully away / stand up", True),
}


# --------------------------------------------------------------------------
# Face detection module (Section III-E)
# --------------------------------------------------------------------------
def get_face_detector(quantized=False):
    """Load the pretrained OpenCV DNN face detector (no training / fine-tuning)."""
    if quantized:
        model_file = os.path.join(BASE_DIR, "models", "opencv_face_detector_uint8.pb")
        config_file = os.path.join(BASE_DIR, "models", "opencv_face_detector.pbtxt")
        loader = lambda: cv2.dnn.readNetFromTensorflow(model_file, config_file)
    else:
        model_file = os.path.join(BASE_DIR, "models", "res10_300x300_ssd_iter_140000.caffemodel")
        config_file = os.path.join(BASE_DIR, "models", "deploy.prototxt")
        loader = lambda: cv2.dnn.readNetFromCaffe(config_file, model_file)
    for path in (model_file, config_file):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Missing model file: {path}\nSee README.md, section 'Download the face-detector model'."
            )
    return loader()


def find_faces(img, model):
    """Return every face box (x1, y1, x2, y2) in pixels with confidence > 0.5."""
    return [box for box, _conf in find_faces_conf(img, model)]


def find_faces_conf(img, model):
    """Like :func:`find_faces` but also returns each detection's confidence.

    Returns a list of ``((x1, y1, x2, y2), confidence)`` tuples.  The raw
    confidence is needed by the log-only recording mode so that thresholds can
    be replayed offline.
    """
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300), MEAN_VALUES)
    model.setInput(blob)
    res = model.forward()
    faces = []
    for i in range(res.shape[2]):
        confidence = float(res[0, 0, i, 2])
        if confidence > CONF_THRESHOLD:
            box = res[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")
            faces.append(((int(x1), int(y1), int(x2), int(y2)), confidence))
    return faces


# --------------------------------------------------------------------------
# Calibration and tracking maths (Section III-F / III-G)
# --------------------------------------------------------------------------
def box_centre_x(box):
    """Eq. (1):  c_x = (x1 + x2) / 2"""
    return (box[0] + box[2]) / 2.0


def classify_deviation(face, reference, tolerance=TOLERANCE_PX,
                       tolerance_mode: str = "fixed",
                       tolerance_frac: float = TOLERANCE_FRAC) -> tuple:
    """
    Eqs. (2)-(3).  dx = c_x - c_x0 ;  deviation if |dx| > tolerance.
    Negative dx -> face moved to the LEFT of the camera image,
    positive dx -> RIGHT of the camera image (the image is not mirrored).

    tolerance_mode:
      "fixed"     : tolerance is a fixed pixel value (tau).
      "normalised": tolerance = tolerance_frac * face width (px). Addresses
                    the weakness that a fixed 30 px rule is too tight for a
                    large face and too loose for a small one.

    Returns (dx, 'left' | 'right' | None).
    """
    dx = box_centre_x(face) - box_centre_x(reference)
    if tolerance_mode == "normalised":
        w = face[2] - face[0]
        eff_tol = tolerance_frac * w if w > 0 else tolerance
    else:
        eff_tol = tolerance
    if dx < -eff_tol:
        return dx, "left"
    if dx > eff_tol:
        return dx, "right"
    return dx, None


# --------------------------------------------------------------------------
# Optional evaluation log  (numbers and timestamps only - never images)
# --------------------------------------------------------------------------
class EventLog:
    FIELDS = ["session_id", "participant", "lighting", "seating",
              "tolerance_mode", "tolerance_frac", "seed",
              "t", "event",
              "condition", "expected", "detail", "dx", "n_faces",
              "warning_count", "proc_ms", "e2e_ms", "cpu_pct", "rss_mb",
              # raw per-frame fields (log-only recording mode; empty otherwise)
              "raw_dx", "box_x1", "box_y1", "box_x2", "box_y2",
              "face_w", "confidence"]

    def __init__(self, path=None, meta=None):
        self.meta = meta or {}
        self._file = None
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self._file = open(path, "w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
            self._writer.writeheader()

    def write(self, **row):
        if self._file:
            self._writer.writerow({**self.meta, **row})

    def close(self):
        if self._file:
            self._file.close()
            self._file = None


def _screen_size():
    try:
        import ctypes
        u = ctypes.windll.user32                               # Windows
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1366, 768


def place_window(where="corner", size=FRAME_SIZE[0]):
    """Always-on-top video window: 'center' for calibration, 'corner' (top-right) for monitoring."""
    try:
        sw, sh = _screen_size()
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        if where == "center":
            cv2.moveWindow(WINDOW, max((sw - size) // 2, 0), max((sh - size) // 2 - 30, 0))
        else:
            cv2.moveWindow(WINDOW, max(sw - size - 20, 0), 0)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass                                                   # cosmetic only


# --------------------------------------------------------------------------
# Reproducibility helpers
# --------------------------------------------------------------------------
def real_cpu_name():
    """A human-readable CPU model name.

    ``platform.processor()`` on Windows only returns a family/model number
    (e.g. "Intel64 Family 6 Model 140 Stepping 1").  Try progressively richer
    sources and fall back to the platform string.
    """
    # Windows registry: the friendly "ProcessorNameString".
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        winreg.CloseKey(key)
        if name:
            return name.strip()
    except Exception:
        pass
    # Linux / macOS.
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            import subprocess
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
            if out.strip():
                return out.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def file_sha256(path):
    """SHA-256 hex digest of a file (used to pin model files in the log)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_checksums():
    """SHA-256 of every file in ``models/`` as ``name=sha256;...`` (for the log)."""
    mdir = os.path.join(BASE_DIR, "models")
    parts = []
    if os.path.isdir(mdir):
        for name in sorted(os.listdir(mdir)):
            path = os.path.join(mdir, name)
            if os.path.isfile(path):
                try:
                    parts.append(f"{name}={file_sha256(path)}")
                except OSError:
                    pass
    return ";".join(parts) if parts else "none"


# --------------------------------------------------------------------------
# One monitoring session (Sections III-D, III-H, III-I)
# --------------------------------------------------------------------------
class MonitoringSession:
    def __init__(self, model, is_active, log=None, schedule=None, on_state=None, guided=True,
                 tolerance_mode="fixed", tolerance_frac=TOLERANCE_FRAC, record_mode=False,
                 frame_source=None):
        self.model = model
        self.guided = guided                # guided calibration (default) or classic 5 s hold
        self.calibration = None
        self.is_active = is_active          # callable -> bool ("monitoring_active" flag)
        self.log = log or EventLog()
        self.schedule = schedule            # None in normal use; list of trials in eval mode
        self.on_state = on_state or (lambda state, warnings, message=None: None)   # tells the web layer what is happening
        self.tolerance_mode = tolerance_mode   # "fixed" or "normalised"
        self.tolerance_frac = tolerance_frac   # used when mode == "normalised"
        self.record_mode = record_mode      # log-only: raw per-frame data, no warnings/blind period
        # Optional injectable frame source (any object with read()/grab()/release()/
        # isOpened()).  Lets a recorded sequence be pushed through the live code path.
        self.frame_source = frame_source

        # Session state - reset at the start of every session (Section III-H)
        self.warning_count = 0              # W
        self.reference = None               # reference face box
        self.calibrated = False
        self.terminated = False
        self.eval_origin = None
        self._open_trial = None
        self._t0 = None
        self._last_sample = -1.0
        self._absent_run = 0                # consecutive frames with no face
        self._dx_hist = []                  # recent dx values for smoothing
        self._proc = psutil.Process() if (psutil and log) else None
        if self._proc:
            self._proc.cpu_percent(None)    # prime the counter

    # ---- helpers --------------------------------------------------------
    def _set(self, state, message=None):
        self.on_state(state, self.warning_count, message)

    def _now(self):
        return time.time() - self._t0

    def _log(self, event, t=None, **kw):
        self.log.write(t=round(self._now() if t is None else t, 3), event=event, **kw)

    def _sample_resources(self, now):
        if self._proc and now - self._last_sample >= 1.0:
            self._last_sample = now
            self._log("sys", cpu_pct=self._proc.cpu_percent(None),
                      rss_mb=round(self._proc.memory_info().rss / 1e6, 1))

    def _detect(self, frame):
        t = time.perf_counter()
        faces = find_faces(frame, self.model)
        return faces, (time.perf_counter() - t) * 1000.0

    def _show(self, display):
        """Show the frame; return True if the exit key was pressed."""
        cv2.imshow(WINDOW, display)
        return (cv2.waitKey(1) & 0xFF) == EXIT_KEY

    def _notify(self, cap, frame, message):
        """Warning display: red text for 2 s, then a 1 s pause (Section III-H)."""
        shown = frame.copy()
        cv2.putText(shown, message, (10, 30), FONT, 0.5, RED, 2, cv2.LINE_AA)
        cv2.imshow(WINDOW, shown)
        cv2.waitKey(MESSAGE_MS)
        time.sleep(PAUSE_S)
        for _ in range(FLUSH_FRAMES):       # discard frames that piled up during the pause
            cap.grab()

    # ---- evaluation timeline -------------------------------------------
    def _eval_state(self, eval_t):
        cycle = REST_S + ACTION_S
        idx = int(eval_t // cycle)
        if idx >= len(self.schedule):
            return None
        offset = eval_t - idx * cycle
        return idx, offset >= REST_S

    def _update_trials(self, eval_t):
        """Log trial_start / trial_end at their *scheduled* times; return state or None."""
        cycle = REST_S + ACTION_S
        state = self._eval_state(eval_t)
        active_idx = state[0] if (state and state[1]) else None
        if self._open_trial is not None and self._open_trial != active_idx:
            i = self._open_trial
            self._log("trial_end", t=self.eval_origin + i * cycle + REST_S + ACTION_S,
                      condition=self.schedule[i], expected=int(CONDITIONS[self.schedule[i]][1]),
                      detail=i)
            self._open_trial = None
        if active_idx is not None and self._open_trial is None:
            self._open_trial = active_idx
            c = self.schedule[active_idx]
            self._log("trial_start", t=self.eval_origin + active_idx * cycle + REST_S,
                      condition=c, expected=int(CONDITIONS[c][1]), detail=active_idx)
        return state

    def _draw_prompt(self, display, state):
        idx, in_action = state
        text, _ = CONDITIONS[self.schedule[idx]]
        label = "NOW: " if in_action else "Next: "
        colour = (0, 200, 0) if in_action else WHITE
        cv2.putText(display, f"{label}{text}", (5, 288), FONT, 0.45, colour, 1, cv2.LINE_AA)
        cv2.putText(display, f"Trial {idx + 1}/{len(self.schedule)}", (5, 15), FONT, 0.45, WHITE, 1, cv2.LINE_AA)

    @staticmethod
    def _env_info():
        return (f"python={platform.python_version()};opencv={cv2.__version__};"
                f"os={platform.platform()};cpu={real_cpu_name()}")

    @staticmethod
    def _pick_face(faces):
        """Pick the face to track: the largest box (closest / most prominent candidate)."""
        return max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

    @staticmethod
    def _pick_face_conf(dets):
        """Like :meth:`_pick_face` but for ``(box, confidence)`` detection tuples."""
        return max(dets, key=lambda bc: (bc[0][2] - bc[0][0]) * (bc[0][3] - bc[0][1]))

    # ---- main loop ------------------------------------------------------
    def run(self):
        cap = self.frame_source if self.frame_source is not None else cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print("Error: Could not open video device.")
            self._set("error")
            return

        self._t0 = time.time()
        if self.guided:
            self.calibration = GuidedCalibration(
                tolerance=TOLERANCE_PX, frame_size=FRAME_SIZE[0], display_size=CALIBRATION_DISPLAY,
                tolerance_mode=self.tolerance_mode, tolerance_frac=self.tolerance_frac,
                log=lambda ev, detail="": self._log(ev, detail=detail))
            place_window("center", CALIBRATION_DISPLAY)
        else:
            place_window("corner")
        self._set("calibrating")
        self._log("session_start", detail=self._env_info())
        self._log("model", detail=model_checksums())
        if self.guided:
            print("Calibration: follow the instructions in the video window...")
        else:
            print(f"Position your head in front of the camera. Calibration in progress "
                  f"for {CALIBRATION_SECONDS} seconds...")
        reason = "stopped"

        try:
            while self.is_active():
                t_cap = time.perf_counter()                 # capture -> decision timing
                ok, frame = cap.read()
                if not ok:
                    print("Failed to capture image from camera.")
                    reason = "camera_error"
                    break
                frame = cv2.resize(frame, FRAME_SIZE)
                now = self._now()
                self._sample_resources(now)
                display = cv2.flip(frame, 1)          # selfie view: your left is the preview's left

                # ---- Calibration (Section III-F) --------------------------
                if not self.calibrated:
                    if self.guided:
                        faces, _ = self._detect(frame)
                        try:
                            display, cal = self.calibration.update(frame, faces, now)
                        except Exception as exc:
                            print(f"Calibration error: {exc}")
                            self._log("calib_error", detail=str(exc))
                            reason = "calibration_error"
                            break
                        if cal == "done":
                            self.reference = tuple(self.calibration.reference)
                            self.calibrated, self.eval_origin = True, now
                            self._absent_run, self._dx_hist = 0, []
                            print("Calibration complete. Monitoring for head movements...")
                            self._log("calibrated", detail=str(tuple(round(v, 1) for v in self.reference)))
                            place_window("corner")        # shrink to the corner for the exam
                            self._set("monitoring")
                        elif cal == "failed":
                            print("Calibration did not complete (no stable face position).")
                            reason = "calibration_timeout"
                            break
                    else:
                        if now < CALIBRATION_SECONDS:
                            cv2.putText(display, "Hold...", (50, 50), FONT, 1, WHITE, 2, cv2.LINE_AA)
                        else:
                            faces, _ = self._detect(frame)
                            if faces:
                                self.reference = self._pick_face(faces)   # largest box, as in tracking
                                self.calibrated = True
                                self.eval_origin = now
                                print("Calibration complete. Monitoring for head movements...")
                                self._log("calibrated", detail=str(self.reference))
                                self._set("monitoring")
                    if self._show(display):
                        reason = "quit_key"
                        break
                    continue

                # ---- Evaluation prompts (eval mode only) ------------------
                if self.schedule:
                    state = self._update_trials(now - self.eval_origin)
                    if state is None:
                        reason = "eval_complete"
                        break
                    self._draw_prompt(display, state)

                # ---- Tracking (Section III-G) -----------------------------
                # Log-only recording mode: write raw per-frame detection data and
                # skip ALL decision logic (no smoothing, debounce, warning, blind
                # period or termination).  Any tau / fraction can then be replayed
                # offline on identical behaviour.
                if self.record_mode:
                    t = time.perf_counter()
                    dets = find_faces_conf(frame, self.model)
                    proc_ms = (time.perf_counter() - t) * 1000.0
                    e2e_ms = (time.perf_counter() - t_cap) * 1000.0
                    if dets:
                        (x1, y1, x2, y2), conf = self._pick_face_conf(dets)
                        raw_dx = box_centre_x((x1, y1, x2, y2)) - box_centre_x(self.reference)
                        self._log("frame", n_faces=len(dets), proc_ms=round(proc_ms, 2),
                                  e2e_ms=round(e2e_ms, 2),
                                  raw_dx=round(raw_dx, 1), box_x1=x1, box_y1=y1,
                                  box_x2=x2, box_y2=y2, face_w=x2 - x1,
                                  confidence=round(conf, 4))
                    else:
                        self._log("frame", n_faces=0, proc_ms=round(proc_ms, 2),
                                  e2e_ms=round(e2e_ms, 2))
                    if self._show(display):
                        reason = "quit_key"
                        break
                    continue

                faces, proc_ms = self._detect(frame)
                e2e_ms = (time.perf_counter() - t_cap) * 1000.0   # capture -> decision
                if faces:
                    self._absent_run = 0
                    face = self._pick_face(faces)
                    dx, _ = classify_deviation(face, self.reference,
                                               tolerance_mode=self.tolerance_mode,
                                               tolerance_frac=self.tolerance_frac)
                    # smooth dx to suppress detector jitter
                    self._dx_hist.append(dx)
                    if len(self._dx_hist) > DX_SMOOTH:
                        self._dx_hist.pop(0)
                    dx_s = sum(self._dx_hist) / len(self._dx_hist)
                    _, deviation = classify_deviation(
                        (self.reference[0] + dx_s, self.reference[1],
                         self.reference[2] + dx_s, self.reference[3]),
                        self.reference, tolerance_mode=self.tolerance_mode,
                        tolerance_frac=self.tolerance_frac)
                    face = (self.reference[0] + dx_s, self.reference[1],
                            self.reference[2] + dx_s, self.reference[3])
                else:
                    self._absent_run += 1
                    self._dx_hist.clear()
                    face, dx_s = None, None
                    deviation = "absent" if self._absent_run >= ABSENT_DEBOUNCE else None
                self._log("frame", dx=None if dx_s is None else round(dx_s, 1),
                          n_faces=len(faces), proc_ms=round(proc_ms, 2),
                          e2e_ms=round(e2e_ms, 2))

                # ---- Warning and session control (Section III-H, Eq. 4) ---
                if deviation:
                    self.warning_count += 1                   # W <- W + 1
                    self._log("warning", detail=deviation, warning_count=self.warning_count,
                              dx=None if dx_s is None else round(dx_s, 1),
                              e2e_ms=round(e2e_ms, 2))
                    page_msg = ("your face left the camera view" if deviation == "absent"
                                else "you moved out of the calibration frame")
                    self._set("monitoring", f"Warning {self.warning_count}/{WARNING_LIMIT}: {page_msg}")
                    if self.schedule is None and self.warning_count >= WARNING_LIMIT:
                        self.terminated = True                # stop if W >= 3
                        self._notify(cap, display, f"Session ended: {WARNING_LIMIT} warnings")
                        reason = "warning_limit"
                        break
                    # 'left'/'right' are camera-image directions (Eqs. 2-3); the preview is mirrored,
                    # so they are shown from the candidate's point of view (swapped).
                    what = {"left": "face moved right", "right": "face moved left",
                            "absent": "face not visible"}[deviation]
                    suffix = f"{self.warning_count}/{WARNING_LIMIT}" if self.schedule is None \
                        else f"{self.warning_count}"
                    self._notify(cap, display, f"Warning {suffix}: {what}")
                    continue

                if self._show(display):
                    reason = "quit_key"
                    break
        finally:
            self._set({"warning_limit": "ended_warnings", "camera_error": "error", "calibration_timeout": "error"}.get(reason, "ended"))
            self._log("session_end", detail=reason)
            cap.release()
            cv2.destroyAllWindows()
            self.log.close()
        return reason


# --------------------------------------------------------------------------
# Web layer (Section III-B)
# --------------------------------------------------------------------------
CLASSIC_CALIBRATION = False                       # set by --classic-calibration
TOLERANCE_MODE = "fixed"                          # set by --tolerance-mode
monitoring_active = False
_start_lock = threading.Lock()
exam_state = {"state": "idle", "warnings": 0, "warning_seq": 0, "warning_text": ""}   # idle | calibrating | monitoring | ended | ended_warnings | error

# No hard-coded default tokens.  Set INVIGILATOR_TOKEN / CANDIDATE_TOKEN in the
# environment, or random ones are generated at launch (printed to the console).
# The two tokens are separate: the invigilator token guards /stop and /reset and
# is NEVER sent to the candidate's browser; the candidate token is embedded in the
# served page and only works on /candidate-end (so a candidate cannot use it to
# stop or reset the session, and cannot read the invigilator token from the page).
INVIGILATOR_TOKEN = os.environ.get("INVIGILATOR_TOKEN") or None
CANDIDATE_TOKEN = os.environ.get("CANDIDATE_TOKEN") or None


def _token_ok(req):
    """True if the request carries the correct invigilator token (/stop, /reset)."""
    supplied = (req.args.get("token") or req.form.get("token")
                or req.headers.get("X-Invigilator-Token"))
    return INVIGILATOR_TOKEN is not None and supplied == INVIGILATOR_TOKEN


def _candidate_token_ok(req):
    """True if the request carries the correct candidate token (/candidate-end only)."""
    supplied = (req.args.get("token") or req.form.get("token")
                or req.headers.get("X-Candidate-Token"))
    return CANDIDATE_TOKEN is not None and supplied == CANDIDATE_TOKEN


def _on_state(state, warnings, message=None):
    exam_state.update(state=state, warnings=warnings)
    if message:                                   # new warning: the exam page shows it for ~3 s
        exam_state["warning_seq"] += 1
        exam_state["warning_text"] = message


def _monitoring_worker():
    global monitoring_active
    try:
        MonitoringSession(get_face_detector(), lambda: monitoring_active, on_state=_on_state,
                          guided=not CLASSIC_CALIBRATION,
                          tolerance_mode=TOLERANCE_MODE, tolerance_frac=TOLERANCE_FRAC).run()
    except Exception as exc:                      # never leave the flag stuck on
        print(f"Monitoring stopped because of an error: {exc}")
        _on_state("error", 0)
    finally:
        monitoring_active = False                 # allows a new session afterwards


def run_monitoring():
    """Returns a short message; starts at most one monitoring thread."""
    global monitoring_active
    with _start_lock:
        if monitoring_active:
            print("Monitoring is already running.")
            return "Monitoring already running."
        if exam_state["state"] == "ended_warnings":
            return "Session ended after 3 warnings. Contact the invigilator."
        monitoring_active = True
        _on_state("calibrating", 0)
    threading.Thread(target=_monitoring_worker, daemon=True).start()
    return "Monitoring started!"


# --- the demonstration exam page (embedded, so no templates folder is needed) ---
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Demonstration Computer-Based Examination</title>
<style>
  body { font-family: Arial, sans-serif; background:#f4f6f8; margin:0; color:#1a202c; }
  header { background:#1f3a5f; color:#fff; padding:14px 24px; display:flex; justify-content:space-between; align-items:center; }
  #timer { font-size:20px; font-weight:bold; }
  main { max-width:760px; margin:20px auto; background:#fff; padding:22px 28px; border-radius:8px; box-shadow:0 1px 4px rgba(0,0,0,.12); }
  #banner { padding:10px 14px; border-left:4px solid; margin-bottom:16px; font-weight:bold; }
  .wait { background:#fff8e1; border-color:#f0ad00; }
  .ok   { background:#e8f5e9; border-color:#2b7a3d; }
  .bad  { background:#fdecea; border-color:#b83232; }
  .done { background:#e3f2fd; border-color:#1f6fb2; }
  .q { margin:18px 0; } .q p { font-weight:bold; margin-bottom:6px; }
  label { display:block; margin:4px 0; }
  #exam.hidden { filter:blur(6px); pointer-events:none; user-select:none; }
  #exam.locked { opacity:.5; pointer-events:none; }
  button { font-size:16px; padding:10px 22px; border:0; border-radius:6px; background:#1f3a5f; color:#fff; cursor:pointer; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  small { color:#555; }
  #warnLine { position:fixed; top:0; left:0; right:0; z-index:10; padding:12px 20px; text-align:center;
              background:#b83232; color:#fff; font-weight:bold; font-size:16px;
              white-space:nowrap; overflow:hidden; text-overflow:ellipsis; display:none; }
</style>
</head>
<body>
<div id="warnLine"></div>
<header>
  <div><strong>Demonstration Computer-Based Examination</strong></div>
  <div id="timer">--:--</div>
</header>
<main>
  <div id="banner" class="wait">Starting monitoring…</div>
  <small>Your webcam is used only to check that your face stays near its starting position.
  Nothing is recorded or sent anywhere. A warning is an indication, not a finding of misconduct;
  a human invigilator decides. Moving sideways or leaving the camera view gives a warning;
  the third warning ends the session.</small>

  <div id="exam" class="hidden"></div>
  <button id="submitBtn" disabled>Submit exam</button>
</main>

<script>
  const DURATION_MIN = 5;                     // change to your exam length
  const TOKEN = "__CANDIDATE_TOKEN__";      // injected by the server; used only for /candidate-end
  const QUESTIONS = [
    { q: "Which of these numbers is prime?", o: ["15", "21", "29", "33"] },
    { q: "What is the capital city of Nigeria?", o: ["Lagos", "Abuja", "Kano", "Ibadan"] },
    { q: "Which Python keyword defines a function?", o: ["func", "define", "def", "lambda"] },
    { q: "What is the default port for HTTP?", o: ["21", "80", "443", "8080"] },
    { q: "What is 2 to the power of 5?", o: ["10", "16", "25", "32"] }
  ];

  const banner = document.getElementById('banner');
  const examEl = document.getElementById('exam');
  const timerEl = document.getElementById('timer');
  const submitBtn = document.getElementById('submitBtn');
  let lastSeq = null, warnTimer = null;
  let started = false, finished = false, remaining = DURATION_MIN * 60, clock = null;

  QUESTIONS.forEach((item, i) => {
    const d = document.createElement('div'); d.className = 'q';
    d.innerHTML = `<p>${i + 1}. ${item.q}</p>` +
      item.o.map(t => `<label><input type="radio" name="q${i}" value="${t}"> ${t}</label>`).join('');
    examEl.appendChild(d);
  });

  function showWarning(text) {                 // one line, visible for 3 seconds
    const w = document.getElementById('warnLine');
    w.textContent = text; w.style.display = 'block';
    clearTimeout(warnTimer);
    warnTimer = setTimeout(() => { w.style.display = 'none'; }, 3000);
  }
  function setBanner(text, cls) { banner.textContent = text; banner.className = cls; }
  function lockExam() {
    finished = true; clearInterval(clock);
    examEl.classList.add('locked'); examEl.classList.remove('hidden'); submitBtn.disabled = true;
  }
  function fmt(s) { return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); }

  function startExamClock() {                 // the exam begins when monitoring becomes active
    started = true;
    examEl.classList.remove('hidden'); submitBtn.disabled = false;
    timerEl.textContent = fmt(remaining);
    clock = setInterval(() => {
      remaining--; timerEl.textContent = fmt(Math.max(remaining, 0));
      if (remaining <= 0) submitExam(true);
    }, 1000);
  }

  function submitExam(auto) {
    if (finished) return;
    if (!auto && !confirm('Submit your exam now?')) return;
    const answered = QUESTIONS.filter((_, i) => document.querySelector(`input[name=q${i}]:checked`)).length;
    lockExam();
    fetch('/candidate-end?token=' + encodeURIComponent(TOKEN)).catch(() => {});  // exam over -> monitoring over
    setBanner(`Exam submitted (${answered}/${QUESTIONS.length} answered). Monitoring has ended.`, 'done');
  }
  submitBtn.onclick = () => submitExam(false);

  async function poll() {
    if (finished) return;
    let s;
    try { s = await (await fetch('/status')).json(); } catch (e) { return; }
    if (lastSeq === null) lastSeq = s.warning_seq;                 // ignore warnings from before this page load
    else if (s.warning_seq !== lastSeq) { lastSeq = s.warning_seq; showWarning(s.warning_text); }
    if (s.state === 'calibrating') {
      setBanner('Calibrating — follow the instructions in the video window in the centre of your screen…', 'wait');
    } else if (s.state === 'monitoring') {
      if (!started) startExamClock();
      setBanner(`Monitoring active. Warnings: ${s.warnings} of 3.`, 'ok');
    } else if (s.state === 'ended_warnings') {
      lockExam();
      setBanner('Exam ended: the monitoring session was terminated after 3 warnings. ' +
                'Please contact your invigilator, who will review the case.', 'bad');
    } else if (s.state === 'error') {
      lockExam();
      setBanner('Monitoring could not start (camera, lighting or calibration problem). Contact your invigilator.', 'bad');
    } else if ((s.state === 'idle' || s.state === 'ended') && !started) {
      fetch('/start').catch(() => {});        // e.g. after a page refresh: try again
    } else if (s.state === 'ended' && started) {
      lockExam();
      setBanner('Monitoring was stopped. Please contact your invigilator.', 'bad');
    }
  }

  // Exam page opens -> monitoring starts automatically; no Start/Stop buttons.
  fetch('/start').catch(() => setBanner('Cannot reach the monitoring server.', 'bad'));
  setInterval(poll, 500);
  window.addEventListener('beforeunload', () => { if (!finished) navigator.sendBeacon('/candidate-end?token=' + encodeURIComponent(TOKEN)); });
</script>
</body>
</html>
"""


@app.route("/")
@app.route("/index")
def index():
    # Inject the CANDIDATE token (never the invigilator token) so the candidate's
    # own page can call the token-protected /candidate-end endpoint (submit / tab
    # close).  The invigilator token is not present anywhere in the served page.
    html = INDEX_HTML.replace("__CANDIDATE_TOKEN__", CANDIDATE_TOKEN or "")
    return Response(html, mimetype="text/html")   # exam page; monitoring starts automatically


@app.route("/start")
def start():
    return run_monitoring()


@app.route("/stop", methods=["GET", "POST"])
def stop():
    """Invigilator-only stop: requires ?token=... matching INVIGILATOR_TOKEN."""
    if not _token_ok(request):
        return "Unauthorized", 401
    global monitoring_active
    monitoring_active = False   # the monitoring thread releases the camera and closes the window
    return "Monitoring stopped!"


@app.route("/candidate-end", methods=["GET", "POST"])
def candidate_end():
    """Candidate's own session end (exam submit or tab close).
    Token-protected with the CANDIDATE token (embedded in the served page), which
    is separate from the invigilator token and only works on this endpoint."""
    if not _candidate_token_ok(request):
        return "Unauthorized", 401
    global monitoring_active
    monitoring_active = False
    return "Monitoring ended."


@app.route("/status")
def status():
    return jsonify(exam_state)  # the page polls this to show progress / lock itself after termination


@app.route("/reset")
def reset():
    """Invigilator override: clears a terminated session so the candidate can resume.
    Requires ?token=... matching INVIGILATOR_TOKEN."""
    if not _token_ok(request):
        return "Unauthorized", 401
    if not monitoring_active:
        _on_state("idle", 0)
    return "Session reset."


# --------------------------------------------------------------------------
# Evaluation entry point
# --------------------------------------------------------------------------
def build_schedule(participant, reps):
    rng = random.Random(participant)             # same participant id -> same order
    trials = list(CONDITIONS) * reps
    rng.shuffle(trials)
    return trials


def run_eval(args):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    session_id = f"{args.eval}_{stamp}"
    prefix = "record" if args.record else "eval"
    path = os.path.join(BASE_DIR, "logs", f"{prefix}_{session_id}.csv")
    seed = args.eval                              # build_schedule seeds RNG with the participant id
    meta = {"session_id": session_id, "participant": args.eval,
            "lighting": args.lighting, "seating": args.seating,
            "tolerance_mode": args.tolerance_mode,
            "tolerance_frac": args.tolerance_frac, "seed": seed}
    schedule = build_schedule(args.eval, args.reps)
    total = len(schedule) * (REST_S + ACTION_S)
    mode = "log-only recording" if args.record else "evaluation"
    print(f"{mode.capitalize()} session {session_id}: {len(schedule)} trials, about "
          f"{(total + 45) / 60:.1f} minutes. Press 'q' to abort.")
    session = MonitoringSession(get_face_detector(args.quantized), lambda: True,
                                log=EventLog(path, meta), schedule=schedule,
                                guided=not args.classic_calibration,
                                tolerance_mode=args.tolerance_mode,
                                tolerance_frac=args.tolerance_frac,
                                record_mode=args.record)
    reason = session.run()
    print(f"Finished ({reason}). Log saved to {path}")
    if reason != "eval_complete":
        print("WARNING: session did not complete; analyze_results.py will ignore it.")


def parse_args():
    p = argparse.ArgumentParser(description="Face-controlled invigilation prototype")
    p.add_argument("--eval", metavar="PARTICIPANT_ID",
                   help="run the scripted evaluation protocol instead of the web app")
    p.add_argument("--lighting", default="normal", help="label: normal | dim | backlit ...")
    p.add_argument("--seating", default="desk", help="label: desk | laptop | far ...")
    p.add_argument("--reps", type=int, default=3, help="repetitions of each condition")
    p.add_argument("--classic-calibration", action="store_true",
                   help="use the plain 5 s 'Hold...' calibration instead of the guided one")
    p.add_argument("--quantized", action="store_true", help="use the quantised TensorFlow detector")
    p.add_argument("--record", action="store_true",
                   help="log-only recording mode (with --eval): raw per-frame data, "
                        "no warnings / blind period; replay with replay_sweep.py")
    p.add_argument("--tolerance-mode", default="fixed", choices=["fixed", "normalised"],
                   help="tolerance mode: fixed px or fraction of face width")
    p.add_argument("--tolerance-frac", type=float, default=0.10,
                   help="fraction of face width used when --tolerance-mode normalised")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    CLASSIC_CALIBRATION = args.classic_calibration
    TOLERANCE_MODE = args.tolerance_mode
    TOLERANCE_FRAC = args.tolerance_frac
    if args.eval:
        run_eval(args)
    else:
        # No hard-coded default tokens: use INVIGILATOR_TOKEN / CANDIDATE_TOKEN
        # from the environment, otherwise generate random ones at launch.
        if not INVIGILATOR_TOKEN:
            INVIGILATOR_TOKEN = secrets.token_urlsafe(24)
            print("=" * 70)
            print("No INVIGILATOR_TOKEN set. Generated one for this run:")
            print(f"    {INVIGILATOR_TOKEN}")
            print("Use it for /stop and /reset?token=... (invigilator only).")
            print("Set the INVIGILATOR_TOKEN env var to keep a stable token.")
            print("=" * 70)
        if not CANDIDATE_TOKEN:
            CANDIDATE_TOKEN = secrets.token_urlsafe(24)
            print("=" * 70)
            print("No CANDIDATE_TOKEN set. Generated one for this run:")
            print(f"    {CANDIDATE_TOKEN}")
            print("It is embedded in the exam page and only works on /candidate-end.")
            print("Set the CANDIDATE_TOKEN env var to keep a stable token.")
            print("=" * 70)
        # debug=False: Flask's reloader would start a second process that fights for the camera
        app.run(debug=False, host=args.host, port=args.port, threaded=True)