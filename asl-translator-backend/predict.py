import cv2
import mediapipe as mp
import numpy as np
import pickle
import pyttsx3

# Load trained model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

labels_dict = {
0:'A', 1:'B', 2:'C', 3:'D', 4:'E',
5:'F', 6:'G', 7:'H', 8:'I', 9:'J',
10:'K', 11:'L', 12:'M', 13:'N', 14:'O',
15:'P', 16:'Q', 17:'R', 18:'S', 19:'T',
20:'U', 21:'V', 22:'W', 23:'X', 24:'Y',
25:'Z',
26:'SPACE'
}

engine = pyttsx3.init()

cap = cv2.VideoCapture(0)

mp_draw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

last_pred = None

while True:

    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            data_aux = []

            for lm in hand_landmarks.landmark:
                data_aux.append(lm.x)
                data_aux.append(lm.y)

            if len(data_aux) == 42:

                prediction = model.predict([np.asarray(data_aux)])

                predicted_character = labels_dict[int(prediction[0])]
                cv2.putText(frame,
                            predicted_character,
                            (50,100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2,
                            (0,255,0),
                            3)

                if predicted_character != last_pred:
                    engine.say(predicted_character)
                    engine.runAndWait()
                    last_pred = predicted_character

    cv2.imshow("ASL Translator", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()