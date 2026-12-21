import cv2
from ultralytics import YOLO

VIDEO_PATH = r"D:\PythonProject15\car.mp4"
OUT_VIDEO = "out_track.mp4"
LINE_Y = 1580
VEHICLE_CLS = [2, 3, 5, 7]

model = YOLO("yolov8s.pt")

cap = cv2.VideoCapture(VIDEO_PATH)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    OUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

tracked = dict()
in_count = 0
out_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, classes=VEHICLE_CLS, conf=0.25)
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, tid in zip(boxes, ids):
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            if tid not in tracked:
                tracked[tid] = cy
            else:
                old_y = tracked[tid]
                if old_y < LINE_Y and cy >= LINE_Y:
                    out_count += 1
                if old_y > LINE_Y and cy <= LINE_Y:
                    in_count += 1
                tracked[tid] = cy

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{tid}", (cx, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.line(frame, (0, LINE_Y), (w, LINE_Y), (255, 0, 255), 2)
    text = f"In:{in_count}  Out:{out_count}"
    cv2.putText(frame, text, (w - 320, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 2)

    writer.write(frame)
    cv2.imshow("preview", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()
print("✅ 完成！")
print(f"进入：{in_count}  离开：{out_count}")
print("输出文件：", OUT_VIDEO)