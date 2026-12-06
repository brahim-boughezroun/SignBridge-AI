import cv2
import mediapipe as mp
import csv
import os
import time

DATA_DIR = "data"
CSV_FILE = os.path.join(DATA_DIR, "landmarks.csv")
SAMPLES_PER_SIGN = 500
CAPTURE_INTERVAL = 0.1  # seconds
SIGNS = {
    "1": "hello",
    "2": "yes",
    "3": "no",
    "4": "okey",
    "5": "help",
    "6": "me"
}



mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

os.makedirs(DATA_DIR, exist_ok=True)

header = ["label"]

for i in range(21):
    header.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)

def extract_landmarks(hand_landmarks):
    landmarks = []

    for landmark in hand_landmarks.landmark:
        landmarks.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    return landmarks


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam.")
    exit()

print("       SignBridge AI")
print("Choose a sign:")
print()

for key, sign in SIGNS.items():
    print(f"{key} → {sign}")

print()
print("Press Q to quit.")

current_label = None
sample_count = 0
last_capture_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("❌ Could not read frame.")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Collect data only when a label is selected
            if current_label is not None:

                current_time = time.time()

                if (
                    current_time - last_capture_time
                    >= CAPTURE_INTERVAL
                    and sample_count < SAMPLES_PER_SIGN
                ):

                    landmarks = extract_landmarks(hand_landmarks)

                    with open(CSV_FILE, "a", newline="") as file:

                        writer = csv.writer(file)

                        writer.writerow([
                            current_label
                        ] + landmarks)

                    sample_count += 1
                    last_capture_time = current_time

    # -----------------------------
    # UI
    # -----------------------------

    if current_label is not None:

        text = f"Sign: {current_label}"
        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        text = f"Samples: {sample_count}/{SAMPLES_PER_SIGN}"

        cv2.putText(
            frame,
            text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if sample_count >= SAMPLES_PER_SIGN:

            cv2.putText(
                frame,
                "DONE - Choose another sign",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            current_label = None
            sample_count = 0

    else:

        cv2.putText(
            frame,
            "Press 1-5 to select a sign",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    cv2.imshow("SignBridge AI - Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Select sign
    if chr(key) in SIGNS:

        current_label = SIGNS[chr(key)]
        sample_count = 0
        last_capture_time = 0

        print(
            f"\nCollecting: {current_label}"
        )


cap.release()
cv2.destroyAllWindows()
hands.close()

print(" Data collection finished.")
print(f"Dataset saved to: {CSV_FILE}")