import cv2
import mediapipe as mp
import os
import pickle
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

DATA_DIR = './data'

data = []
labels = []

# Create label map automatically
labels_list = sorted(os.listdir(DATA_DIR))
label_map = {label: i for i, label in enumerate(labels_list)}

print("Label Map:", label_map)

for label in labels_list:

    class_dir = os.path.join(DATA_DIR, label)

    for img_path in os.listdir(class_dir):

        img = cv2.imread(os.path.join(class_dir, img_path))

        # Skip if image not loaded
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            data_aux = []

            for landmark in hand_landmarks.landmark:
                data_aux.append(landmark.x)
                data_aux.append(landmark.y)

            # Ensure 42 values (21 landmarks × x,y)
            if len(data_aux) == 42:
                data.append(data_aux)
                labels.append(label_map[label])

# Convert to numpy arrays
data = np.array(data)
labels = np.array(labels)

# Save dataset
with open('data.pickle', 'wb') as f:
    pickle.dump({
        'data': data,
        'labels': labels,
        'label_map': label_map
    }, f)

print("Dataset created successfully!")
print("Total samples:", len(data))