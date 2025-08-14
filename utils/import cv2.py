# cam_opencv_test.py
import cv2, time

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # force DirectShow on Windows
if not cap.isOpened():
    raise RuntimeError("Could not open camera with CAP_DSHOW. Try index 1 or 2.")

print("Press Q to quit")
while True:
    ok, frame = cap.read()
    if not ok:
        print("Failed to read frame")
        time.sleep(0.2)
        continue
    cv2.imshow("Camera Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
