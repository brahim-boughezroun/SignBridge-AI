import cv2
import mediapipe as mp
import joblib
# ==========================================
# 1. Load trained model
# ==========================================

MODEL_PATH = "models/sign_model.pkl"
model = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully!")

# ==========================================
# 2. MediaPipe setup
# ==========================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# ==========================================
# 3. Extract landmarks
# ==========================================

def extract_landmarks(hand_landmarks):

    landmarks = []

    for landmark in hand_landmarks.landmark:

        landmarks.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    return landmarks


# ==========================================
# 4. Start webcam
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Could not open webcam.")
    exit()


print("🎥 Camera started.")
print("Press Q to quit.")


# ==========================================
# 5. Real-time prediction
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("❌ Could not read frame.")
        break

    # Convert BGR → RGB
    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect hands
    results = hands.process(frame_rgb)

    prediction = "No hand"
    confidence = 0.0


    # ======================================
    # If a hand is detected
    # ======================================

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Extract 63 features
            landmarks = extract_landmarks(
                hand_landmarks
            )

            # Make prediction
            prediction = model.predict(
                [landmarks]
            )[0]

            # Get probabilities
            probabilities = model.predict_proba(
                [landmarks]
            )[0]

            confidence = max(probabilities)


    # ======================================
    # Display prediction
    # ======================================

    text = f"Sign: {prediction}"

    cv2.putText(
        frame,
        text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )


    confidence_text = (
        f"Confidence: {confidence * 100:.1f}%"
    )

    cv2.putText(
        frame,
        confidence_text,
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


    # Show camera
    cv2.imshow(
        "SignBridge AI",
        frame
    )


    # Quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# 6. Cleanup
# ==========================================

cap.release()
cv2.destroyAllWindows()
hands.close()

print("👋 SignBridge stopped.")