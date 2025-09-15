import cv2 as cv
import mediapipe as mp


cam = cv.VideoCapture(0)
mp_face = mp.solutions.face_mesh
mp_face_instance = mp_face.FaceMesh(static_image_mode=False,
               max_num_faces=2,
               refine_landmarks=False,
               min_detection_confidence=0.5,
               min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

line = mp_drawing.DrawingSpec((0,200,0),1)
circle = mp_drawing.DrawingSpec((120,50,200),1,1)
count = 0
eye_closed = False
while True:
    _,frame = cam.read()
    frame = cv.flip(frame,1)
    img_RGB = cv.cvtColor(frame,cv.COLOR_BGR2RGB)
    result = mp_face_instance.process(img_RGB)


    if result.multi_face_landmarks:
        for landmarks in result.multi_face_landmarks:

            mp_drawing.draw_landmarks(frame,landmarks,landmark_drawing_spec=circle,connection_drawing_spec=line)
            for id,lm in enumerate(landmarks.landmark):

                h,w,d = frame.shape

                cx_159, cy_159 = int(landmarks.landmark[159].x * w), int(landmarks.landmark[159].y * h)
                cx_145, cy_145 = int(landmarks.landmark[145].x * w), int(landmarks.landmark[145].y * h)

                cx_33,cy_33 = int(landmarks.landmark[33].x * w), int(landmarks.landmark[33].y * h)
                cx_133,cy_133 = int(landmarks.landmark[133].x * w), int(landmarks.landmark[133].y * h)

                cv.line(frame,(cx_159,cy_159),(cx_145,cy_145),(0,200,0),2)
                cv.line(frame, (cx_33, cy_33), (cx_133, cy_133), (0, 200, 0), 2)

                distance = ((cx_159 - cx_145)**2 + (cy_159 - cy_145)**2)**0.5
                ratio = int(distance / (((cx_33 - cx_133) ** 2 + (cy_33 - cy_133) ** 2) ** 0.5) * 100)
                cv.putText(frame, f"Distance:{str(ratio)}", (20, 90), cv.FONT_HERSHEY_COMPLEX, 1, (200, 100, 250), 2)

                if  (ratio<26) and not eye_closed:
                    count += 1
                    eye_closed = True
                    print(ratio)
                elif (ratio >26):
                    eye_closed = False
                cv.putText(frame,f"Count:{str((count))}",(20,60),cv.FONT_HERSHEY_COMPLEX,1,(200,100,250),2)


    cv.imshow('frame',frame)
    if cv.waitKey(1) & 0xFF==ord('q'):
        break