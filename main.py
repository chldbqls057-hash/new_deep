"""
오스모 카메라 실시간 흰개미 탐지.

모드:
  motion : 학습된 모델 없이 움직임만으로 탐지
  yolo   : 학습된 YOLOv11 가중치(.pt)로 탐지 (train.py로 학습)
  hybrid : 움직임 + YOLO 동시 표시 (기본값, 가중치 없으면 자동으로 motion만 동작)

예:
  python main.py --camera 0
  python main.py --camera 0 --mode yolo --weights models/best.pt

키: 'q' 종료 | 's' 스크린샷
"""
import argparse
import os
from datetime import datetime

import cv2

import enhance
import yolo_model
from camera import Camera
from motion import MotionDetector
from tracker import CentroidTracker


def parse_args():
    p = argparse.ArgumentParser(description="오스모 카메라 실시간 흰개미 탐지")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--mode", choices=["motion", "yolo", "hybrid"], default="hybrid")
    p.add_argument("--weights", type=str, default="models/best.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--min-area", type=int, default=15)
    p.add_argument("--max-area", type=int, default=5000)
    p.add_argument("--infer-every", type=int, default=1, help="N프레임마다 1번 YOLO 추론 (CPU면 2~5 권장)")
    p.add_argument("--zoom", type=float, default=1.0)
    p.add_argument("--sharpen", action="store_true")
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--record", type=str, default="")
    p.add_argument("--log", type=str, default="logs/detections.csv")
    return p.parse_args()


def main():
    args = parse_args()

    use_yolo = args.mode in ("yolo", "hybrid")
    model = None
    if use_yolo:
        if os.path.exists(args.weights):
            print(f"YOLO 가중치 로드: {args.weights}")
            model = yolo_model.load(args.weights)
        else:
            print(f"[경고] 가중치 없음: {args.weights} -> 움직임 탐지로만 동작합니다.")
            use_yolo = False

    use_motion = args.mode in ("motion", "hybrid") or not use_yolo
    motion_detector = MotionDetector(args.min_area, args.max_area) if use_motion else None

    tracker = CentroidTracker()

    writer = None
    if args.record:
        os.makedirs(os.path.dirname(args.record) or ".", exist_ok=True)
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (args.width, args.height))

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    log_is_new = not os.path.exists(args.log)
    log_file = open(args.log, "a", encoding="utf-8")
    if log_is_new:
        log_file.write("timestamp,active_count,total_ids_seen,mode\n")

    print(f"모드: {args.mode} | YOLO: {use_yolo} | 움직임탐지: {use_motion}")
    print("'q' 종료 | 's' 스크린샷")

    frame_idx = 0
    last_yolo_boxes = []

    with Camera(args.camera, args.width, args.height) as cam:
        try:
            while True:
                ok, frame = cam.read()
                if not ok:
                    print("프레임을 읽지 못했습니다. 카메라 연결을 확인하세요.")
                    break

                if args.zoom > 1.0 or args.sharpen or args.clahe:
                    frame = enhance.apply(frame, args.zoom, args.sharpen, args.clahe)

                display = frame.copy()
                all_boxes = []

                if use_motion:
                    m_boxes, _ = motion_detector.detect(frame)
                    for x, y, w, h in m_boxes:
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 1)
                    all_boxes.extend(m_boxes)

                if use_yolo and frame_idx % args.infer_every == 0:
                    last_yolo_boxes = yolo_model.detect(model, frame, args.conf)
                if use_yolo:
                    for x, y, w, h, label, score in last_yolo_boxes:
                        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        cv2.putText(display, f"{label} {score:.2f}", (x, max(0, y - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    all_boxes.extend([(x, y, w, h) for x, y, w, h, _, _ in last_yolo_boxes])

                tracked = tracker.update(all_boxes)
                for oid, (x, y, w, h) in tracked.items():
                    cx, cy = x + w // 2, y + h // 2
                    cv2.circle(display, (cx, cy), 3, (255, 0, 0), -1)
                    cv2.putText(display, f"ID {oid}", (x, y + h + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    trail = tracker.trails.get(oid, [])
                    for i in range(1, len(trail)):
                        cv2.line(display, tuple(map(int, trail[i - 1])), tuple(map(int, trail[i])), (255, 0, 0), 1)

                status = f"활성 개체: {len(tracked)}  누적 ID: {tracker.next_id}  모드: {args.mode}"
                cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Termite Real-time Detection", display)

                if writer:
                    writer.write(display)
                if frame_idx % 30 == 0:
                    log_file.write(f"{datetime.now().isoformat()},{len(tracked)},{tracker.next_id},{args.mode}\n")
                    log_file.flush()

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    path = f"logs/screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(path, display)
                    print(f"스크린샷 저장: {path}")

                frame_idx += 1
        finally:
            if writer:
                writer.release()
            log_file.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
