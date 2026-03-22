import cv2
import os

DATA_DIR = './data'

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# 27 Signs
labels = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','SPACE'
]

dataset_size = 100

cap = cv2.VideoCapture(0)

for label in labels:

    class_dir = os.path.join(DATA_DIR, label)

    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print(f'Collecting data for sign {label}')

    counter = 0

    while counter < dataset_size:

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(frame, 1)

        cv2.putText(frame,
                    f'Sign: {label} | Image: {counter}',
                    (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2)

        cv2.imshow('Collecting Data', frame)

        cv2.waitKey(30)

        cv2.imwrite(os.path.join(class_dir, f'{counter}.jpg'), frame)

        counter += 1

cap.release()
cv2.destroyAllWindows()