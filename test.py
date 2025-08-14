import cv2
for idx in range(5):
    for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:
        cap = cv2.VideoCapture(idx, backend)
        ret, frame = cap.read()
        print(f"Index {idx}, Backend {backend}: {ret}")
        cap.release()