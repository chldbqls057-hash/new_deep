"""
오스모 카메라 실시간 흰개미 탐지.

모드:
  motion : 학습된 모델 없이 움직임만으로 탐지
  yolo   : 학습된 YOLOv11 가중치(.pt)로 탐지 (train.py로 학습)
  hybrid : 움직임 + YOLO 동시 표시 (기본값, 가중치 없으면 자동으로 motion만 동작)

예:
  python main.py --camera 0
  python main.py --camera 0 --mode yolo --weights models/best.pt

키: 'q' 종료 | 's' 스크린샷 | '+'/'-' 실시간 디지털 줌 조절
"""
import argparse
import os
from datetime import datetime

import cv2

import enhance
from camera import Camera
from detector import FrameProcessor

ZOOM_MIN = 1.0
ZOOM_MAX = 4.0
ZOOM_STEP = 0.1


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
    p.add_argument("--zoom", type=float, default=1.0, help="시작 줌 배율 (실행 중 '+'/'-' 키로 조절 가능, 1.0~4.0)")
    p.add_argument("--sharpen", action="store_true")
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--record", type=str, default="")
    p.add_argument("--log", type=str, default="logs/detections.csv")
    p.add_argument("--select-roi", action="store_true",
                    help="시작 시 마우스로 샬레 영역을 드래그 지정 -> 그 밖(책상 등)은 탐지에서 무시")
    p.add_argument("--roi", type=str, default="",
                    help="이전에 --select-roi로 확인한 좌표를 재사용: 'x,y,w,h' 형태")
    return p.parse_args()


def main():
    args = parse_args()

    roi = None  # (x, y, w, h) or None = 전체 화면
    if args.roi:
        try:
            roi = tuple(int(v) for v in args.roi.split(","))
            assert len(roi) == 4
        except Exception:
            print(f"[경고] --roi 형식이 잘못됐습니다 ('{args.roi}'). 'x,y,w,h' 형태여야 합니다. 무시합니다.")
            roi = None

    processor = FrameProcessor(args.mode, args.weights, args.conf, args.min_area, args.max_area,
                                args.infer_every, roi)
    if processor.weights_missing:
        print(f"[경고] 가중치 없음: {args.weights} -> 움직임 탐지로만 동작합니다.")
    elif processor.use_yolo:
        print(f"YOLO 가중치 로드: {args.weights}")

    writer = None
    if args.record:
        os.makedirs(os.path.dirname(args.record) or ".", exist_ok=True)
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (args.width, args.height))

    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    log_is_new = not os.path.exists(args.log)
    log_file = open(args.log, "a", encoding="utf-8")
    if log_is_new:
        log_file.write("timestamp,active_count,total_ids_seen,mode\n")

    print(f"모드: {args.mode} | YOLO: {processor.use_yolo} | 움직임탐지: {processor.use_motion}")
    print("'q' 종료 | 's' 스크린샷 | '+'/'-' 줌 조절")

    zoom = max(ZOOM_MIN, min(args.zoom, ZOOM_MAX))

    with Camera(args.camera, args.width, args.height) as cam:
        try:
            if args.select_roi:
                ok, first_frame = cam.read()
                if ok:
                    print("샬레 영역을 마우스로 드래그한 뒤 ENTER(또는 SPACE)를 누르세요. 취소하려면 C.")
                    rx, ry, rw, rh = cv2.selectROI("Select ROI (ENTER to confirm)", first_frame, showCrosshair=True)
                    cv2.destroyWindow("Select ROI (ENTER to confirm)")
                    if rw > 0 and rh > 0:
                        processor.roi = (rx, ry, rw, rh)
                        print(f"ROI 지정됨: {processor.roi}  (다음에 재사용하려면 --roi {rx},{ry},{rw},{rh})")
                    else:
                        print("ROI 지정 취소됨 -> 전체 화면 사용")

            while True:
                ok, frame = cam.read()
                if not ok:
                    print("프레임을 읽지 못했습니다. 카메라 연결을 확인하세요.")
                    break

                if zoom > 1.0 or args.sharpen or args.clahe:
                    frame = enhance.apply(frame, zoom, args.sharpen, args.clahe)

                display, tracked = processor.process(frame)

                status = (f"활성 개체: {len(tracked)}  누적 ID: {processor.tracker.next_id}  "
                          f"모드: {args.mode}  줌: {zoom:.1f}x")
                cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Termite Real-time Detection", display)

                if writer:
                    writer.write(display)
                if processor.frame_idx % 30 == 0:
                    log_file.write(
                        f"{datetime.now().isoformat()},{len(tracked)},{processor.tracker.next_id},{args.mode}\n")
                    log_file.flush()

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    path = f"logs/screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(path, display)
                    print(f"스크린샷 저장: {path}")
                elif key in (ord("+"), ord("=")):
                    zoom = round(min(ZOOM_MAX, zoom + ZOOM_STEP), 1)
                    print(f"줌: {zoom:.1f}x")
                elif key in (ord("-"), ord("_")):
                    zoom = round(max(ZOOM_MIN, zoom - ZOOM_STEP), 1)
                    print(f"줌: {zoom:.1f}x")
        finally:
            if writer:
                writer.release()
            log_file.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
