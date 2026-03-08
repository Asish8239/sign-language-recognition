import cv2
import os

save_dir = "dataset/train/nothing"
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
count = 0

print("Press 's' to save image | 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture NOTHING class", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        cv2.imwrite(f"{save_dir}/nothing_{count}.jpg", frame)
        print(f"Saved: nothing_{count}.jpg")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
