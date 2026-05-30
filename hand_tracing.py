"""
Hand Tracking with Continuous Voice Feedback + Servo Control
By: Uday + Computer Vision Zone
"""

import math
import cv2
import mediapipe as mp
import pyttsx3
import threading
import time
import serial

#  Arduino Servo Setup
# Change 'COM3' to your Arduino port
ser = serial.Serial('COM3', 115200, timeout=1)
time.sleep(2)  # Give Arduino time to initialize

def send_servo_angles(fingers):
    """
    fingers: list [thumb,index,middle,ring,pinky] with 1=up, 0=down
    Converts to servo angles (0°=down, 180°=up) and sends to Arduino
    """
    angles = [180 if f else 0 for f in fingers]
    msg = ','.join(str(a) for a in angles) + '\n'
    ser.write(msg.encode())

# ----------------- Voice Setup -----------------
engine = pyttsx3.init()
engine.setProperty('rate', 180)  # Adjust speaking speed
voice_queue = []

def voice_thread():
    while True:
        if voice_queue:
            text = voice_queue.pop(1)
            engine.say(text)
            engine.runAndWait()
        else:
            time.sleep(0.01)

threading.Thread(target=voice_thread, daemon=True).start()

def speak(text):
    voice_queue.append(text)

# ----------------- Hand Detector -----------------
class HandDetector:
    def __init__(self, staticMode=False, maxHands=1, modelComplexity=1,
                 detectionCon=0.5, minTrackCon=0.5):

        self.staticMode = staticMode
        self.maxHands = maxHands
        self.modelComplexity = modelComplexity
        self.detectionCon = detectionCon
        self.minTrackCon = minTrackCon
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(static_image_mode=self.staticMode,
                                        max_num_hands=self.maxHands,
                                        model_complexity=modelComplexity,
                                        min_detection_confidence=self.detectionCon,
                                        min_tracking_confidence=self.minTrackCon)
        self.mpDraw = mp.solutions.drawing_utils
        self.tipIds = [4, 8, 12, 16, 20]

    def findHands(self, img, draw=True, flipType=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        allHands = []
        h, w, c = img.shape
        if self.results.multi_hand_landmarks:
            for handType, handLms in zip(self.results.multi_handedness,
                                         self.results.multi_hand_landmarks):
                myHand = {}
                mylmList, xList, yList = [], [], []
                for id, lm in enumerate(handLms.landmark):
                    px, py, pz = int(lm.x * w), int(lm.y * h), int(lm.z * w)
                    mylmList.append([px, py, pz])
                    xList.append(px)
                    yList.append(py)

                xmin, xmax = min(xList), max(xList)
                ymin, ymax = min(yList), max(yList)
                boxW, boxH = xmax - xmin, ymax - ymin
                bbox = xmin, ymin, boxW, boxH
                cx, cy = bbox[0] + (bbox[2] // 2), bbox[1] + (bbox[3] // 2)

                myHand["lmList"] = mylmList
                myHand["bbox"] = bbox
                myHand["center"] = (cx, cy)

                if flipType:
                    if handType.classification[0].label == "Right":
                        myHand["type"] = "Left"
                    else:
                        myHand["type"] = "Right"
                else:
                    myHand["type"] = handType.classification[0].label

                allHands.append(myHand)

                if draw:
                    self.mpDraw.draw_landmarks(img, handLms,
                                               self.mpHands.HAND_CONNECTIONS)
                    cv2.rectangle(img, (bbox[0] - 20, bbox[1] - 20),
                                  (bbox[0] + bbox[2] + 20, bbox[1] + bbox[3] + 20),
                                  (255, 0, 255), 2)
                    cv2.putText(img, myHand["type"], (bbox[0] - 30, bbox[1] - 30),
                                cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
        return allHands, img

    def fingersUp(self, myHand):
        fingers = []
        myHandType = myHand["type"]
        myLmList = myHand["lmList"]
        if self.results.multi_hand_landmarks:
            # Thumb
            if myHandType == "Right":
                fingers.append(1 if myLmList[self.tipIds[0]][0] > myLmList[self.tipIds[0] - 1][0] else 0)
            else:
                fingers.append(1 if myLmList[self.tipIds[0]][0] < myLmList[self.tipIds[0] - 1][0] else 0)
            # Other 4 fingers
            for id in range(1, 5):
                fingers.append(1 if myLmList[self.tipIds[id]][1] < myLmList[self.tipIds[id] - 2][1] else 0)
        return fingers

# ----------------- Main Loop -----------------
def main():
    cap = cv2.VideoCapture(0)
    detector = HandDetector()

    while True:
        success, img = cap.read()
        hands, img = detector.findHands(img, draw=True, flipType=True)

        if hands:
            # Hand 1
            hand1 = hands[0]
            fingers1 = detector.fingersUp(hand1)
            count1 = fingers1.count(1)
            speak(f"Hand one {count1}")
            send_servo_angles(fingers1)  # <-- Send to Arduino

            # Hand 2 (optional)
            if len(hands) == 2:
                hand2 = hands[1]
                fingers2 = detector.fingersUp(hand2)
                count2 = fingers2.count(1)  
                speak(f"Hand two {count2}")
                # You can also control a second set of servos if available

        cv2.imshow("Hand Tracking + Voice + Servo", img)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC key to quit
            break

if __name__ == "__main__":
    main()


