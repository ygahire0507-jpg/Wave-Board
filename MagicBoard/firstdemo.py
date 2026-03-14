import cv2
import numpy as np
import mediapipe as mp
import math
import os
from datetime import datetime
import time

# ===================== FINGER DETECTION =====================

def get_finger_states(hand):
    """
    Returns finger states:
    [thumb, index, middle, ring, pinky]
    1 = up, 0 = down
    """
    fingers = []

    # Thumb (x-axis logic)
    fingers.append(hand.landmark[4].x < hand.landmark[3].x)

    # Other fingers (y-axis logic)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(hand.landmark[tip].y < hand.landmark[pip].y)

    return fingers


# ===================== SMOOTH DRAWING =====================

def smooth_draw(canvas, prev_point, curr_point, color, thickness):
    """
    Ultra smooth drawing with interpolation & jitter control
    """
    if prev_point is None:
        return curr_point

    x1, y1 = prev_point
    x2, y2 = curr_point

    distance = int(math.hypot(x2 - x1, y2 - y1))

    # Ignore very tiny jitter movement
    if distance < 2:
        return prev_point

    steps = distance * 2  # higher interpolation = smoother line

    for i in range(steps):
        t = i / steps
        x = int(x1 + (x2 - x1) * t)
        y = int(y1 + (y2 - y1) * t)
        cv2.circle(canvas, (x, y), thickness, color, -1)

    return curr_point


# ===================== MAIN APPLICATION =====================

def start_wavewrite():

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    library_path = os.path.join(BASE_DIR, "static", "library")

    if not os.path.exists(library_path):
        os.makedirs(library_path)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.85
    )
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    # Reduce resolution for better performance
    cap.set(3, 960)
    cap.set(4, 540)

    ret, frame = cap.read()
    if not ret:
        print("Camera not found")
        time.sleep(0.1)
        return

    h, w, _ = frame.shape

    canvas = np.zeros_like(frame)

    cv2.namedWindow("WaveWrite - Interactive Whiteboard", cv2.WINDOW_NORMAL)

    # ===================== SETTINGS =====================

    draw_color = (0, 0, 255)
    brush_thickness = 2       # Smaller brush
    eraser_radius = 40

    prev_point = None

    # Smoothing variables
    smooth_x, smooth_y = 0, 0
    alpha = 0.35
    min_movement = 3

    # Save button (top right)
    save_btn = (w - 150, 20, w - 30, 75)
    last_save_time = 0
    save_cooldown = 1.5

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # ===================== PROFESSIONAL SAVE BUTTON =====================

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (save_btn[0], save_btn[1]),
            (save_btn[2], save_btn[3]),
            (40, 40, 40),
            -1
        )

        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.rectangle(
            frame,
            (save_btn[0], save_btn[1]),
            (save_btn[2], save_btn[3]),
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "SAVE",
            (save_btn[0] + 40, save_btn[1] + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ===================== HAND PROCESSING =====================

        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]
            fingers = get_finger_states(hand)

            raw_x = int(hand.landmark[8].x * w)
            raw_y = int(hand.landmark[8].y * h)

            # Low-pass smoothing filter
            smooth_x = int(alpha * raw_x + (1 - alpha) * smooth_x)
            smooth_y = int(alpha * raw_y + (1 - alpha) * smooth_y)

            x, y = smooth_x, smooth_y

            index_only = fingers[1] == 1 and sum(fingers) == 1
            current_time = time.time()

            # ===================== SAVE ACTION =====================

            if index_only:
                if save_btn[0] < x < save_btn[2] and save_btn[1] < y < save_btn[3]:
                    if current_time - last_save_time > save_cooldown:

                        filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".png"
                        filepath = os.path.join(library_path, filename)

                        # Save ONLY the canvas (clean board)
                        if np.count_nonzero(canvas) > 0:
                            cv2.imwrite(filepath, canvas)
                            print("Saved:", filepath)
                        else:
                            print("Nothing to save!")

                        last_save_time = current_time
                        prev_point = None
                        prev_point = None

            # ===================== DRAW MODE =====================

            if fingers[1] == 1 and fingers[2] == fingers[3] == fingers[4] == 0:

                if prev_point:
                    movement = math.hypot(x - prev_point[0], y - prev_point[1])
                    if movement > min_movement:
                        prev_point = smooth_draw(
                            canvas,
                            prev_point,
                            (x, y),
                            draw_color,
                            brush_thickness
                        )
                else:
                    prev_point = (x, y)

                cv2.circle(frame, (x, y), 6, draw_color, 2)

            # ===================== ERASE MODE =====================

            elif sum(fingers) >= 4:
                cv2.circle(canvas, (x, y), eraser_radius, (0, 0, 0), -1)
                cv2.circle(frame, (x, y), eraser_radius, (0, 255, 0), 2)
                prev_point = None

            else:
                prev_point = None

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        else:
            prev_point = None

        # ===================== MERGE CANVAS =====================

        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
        inv_mask = cv2.bitwise_not(mask)

        frame_bg = cv2.bitwise_and(frame, frame, mask=inv_mask)
        canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)

        output = cv2.add(frame_bg, canvas_fg)

        cv2.imshow("WaveWrite - Interactive Whiteboard", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ===================== START =====================

if __name__ == "__main__":
    start_wavewrite()