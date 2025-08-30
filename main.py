import cv2
import mediapipe as mp
import time

class PoseDetector:
    def __init__(self, staticImageMode=False, modelComplexity=1, smoothLandmarks=True,
                 enableSegmentation=False, smoothSegmentation=True,
                 minDetectionConfidence=0.5, minTrackingConfidence=0.5):
        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(staticImageMode, modelComplexity, smoothLandmarks,
                                     enableSegmentation, smoothSegmentation,
                                     minDetectionConfidence, minTrackingConfidence)

    def findPose(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)
        if self.results.pose_landmarks and draw:
            self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)
        return img

    def findPosition(self, img, draw=False):
        lmList = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, _ = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 7, (255, 0, 0), cv2.FILLED)
        return lmList

def main():
    cap = cv2.VideoCapture('Videos/V1.mp4')
    if not cap.isOpened():
        print("Error: Cannot open video file.")
        return

    # Capture properties
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0  # fallback if unavailable
    frame_size = (frame_width, frame_height)

    # Define MP4 writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output2.mp4', fourcc, fps, frame_size)

    detector = PoseDetector()
    pTime = 0

    while True:
        success, img = cap.read()
        if not success:
            break

        img = detector.findPose(img)
        lmList = detector.findPosition(img)
        if lmList:
            print(lmList)

        # FPS display
        cTime = time.time()
        fps_display = int(1 / (cTime - pTime)) if pTime else 0
        pTime = cTime
        cv2.putText(img, f'FPS: {fps_display}', (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)

        out.write(img)            # Save frame
        cv2.imshow("Image", img)  # Display frame

        if cv2.waitKey(1) & 0xFF == ord('q') or \
           cv2.getWindowProperty("Image", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
