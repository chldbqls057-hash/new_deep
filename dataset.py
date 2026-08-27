"""
Roboflow 데이터셋 연동 (다운로드 / 실시간 업로드).

API 키는 이 파일이나 채팅에 적지 말고 .env 파일에 저장하세요 (.env.example 참고).

사용 예:
  python dataset.py download --workspace <워크스페이스명> --project <프로젝트명> --version 1
  python dataset.py upload --workspace <워크스페이스명> --project <프로젝트명> --motion-gate
"""
import argparse
import os
import shutil
import time
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()


def cmd_download(args):
    from roboflow import Roboflow

    api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("ROBOFLOW_API_KEY가 없습니다. .env 파일을 만들거나 --api-key로 전달하세요.")

    if os.path.isdir(args.out):
        # roboflow SDK가 대상 폴더가 이미 있으면 조용히 아무것도 안 받아오는 경우가 있어서
        # (이전 버전 폴더가 남아있으면 재다운로드가 통째로 무시됨), 먼저 비워준다.
        shutil.rmtree(args.out)

    rf = Roboflow(api_key=api_key)
    version = rf.workspace(args.workspace).project(args.project).version(args.version)
    dataset = version.download(args.format, location=args.out)

    print(f"\n다운로드 완료: {dataset.location}")
    data_yaml = os.path.join(dataset.location, "data.yaml")
    if os.path.exists(data_yaml):
        print(f"학습 시: python train.py --data \"{data_yaml}\"")


def cmd_upload(args):
    import cv2
    from roboflow import Roboflow

    from camera import Camera
    from motion import MotionDetector

    api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("ROBOFLOW_API_KEY가 없습니다. .env 파일을 만들거나 --api-key로 전달하세요.")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.workspace).project(args.project)
    batch_name = args.batch_name or datetime.now().strftime("osmo_live_%Y%m%d_%H%M%S")
    print(f"연결됨: {args.workspace}/{args.project} (배치: {batch_name})")

    save_dir = os.path.join("data", "images", "raw")
    os.makedirs(save_dir, exist_ok=True)

    motion_detector = MotionDetector() if args.motion_gate else None
    auto_upload = True
    last_upload = 0.0
    uploaded, failed = 0, 0
    last_status = ""

    print("'s' 즉시 업로드 | 'a' 자동 업로드 토글 | 'q' 종료")

    with Camera(args.camera, args.width, args.height) as cam:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("프레임을 읽지 못했습니다.")
                break

            display = frame.copy()
            has_motion = True
            if motion_detector is not None:
                boxes, _ = motion_detector.detect(frame)
                has_motion = len(boxes) > 0
                for x, y, w, h in boxes:
                    cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 1)

            now = time.time()
            key = cv2.waitKey(1) & 0xFF
            do_now = key == ord("s")
            if key == ord("a"):
                auto_upload = not auto_upload
            elif key == ord("q"):
                break

            if auto_upload and (now - last_upload) >= args.interval and has_motion:
                do_now = True

            if do_now:
                stamp = datetime.now().strftime("termite_%Y%m%d_%H%M%S_%f")
                path = os.path.join(save_dir, stamp + ".jpg")
                cv2.imwrite(path, frame)
                try:
                    project.upload(image_path=path, batch_name=batch_name, split=args.split)
                    uploaded += 1
                    last_status = f"업로드 성공: {stamp}.jpg"
                except Exception as e:
                    failed += 1
                    last_status = f"업로드 실패: {e}"
                print(last_status)
                last_upload = now

            cv2.putText(display, f"업로드: {uploaded}  실패: {failed}  자동: {'ON' if auto_upload else 'OFF'}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if last_status:
                cv2.putText(display, last_status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
            cv2.imshow("Osmo -> Roboflow Live Upload", display)

    cv2.destroyAllWindows()
    print(f"\n종료. 업로드 {uploaded}장, 실패 {failed}장. (로컬 사본: {save_dir})")


def main():
    p = argparse.ArgumentParser(description="Roboflow 데이터셋 다운로드 / 실시간 업로드")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = dict(required=True)
    dl = sub.add_parser("download", help="Roboflow에서 라벨링된 데이터셋 받기")
    dl.add_argument("--api-key", type=str, default=None)
    dl.add_argument("--workspace", type=str, **common)
    dl.add_argument("--project", type=str, **common)
    dl.add_argument("--version", type=int, **common)
    dl.add_argument("--format", type=str, default="yolov11")
    dl.add_argument("--out", type=str, default="roboflow_dataset")
    dl.set_defaults(func=cmd_download)

    up = sub.add_parser("upload", help="카메라 화면을 Roboflow에 실시간 자동 업로드")
    up.add_argument("--api-key", type=str, default=None)
    up.add_argument("--workspace", type=str, **common)
    up.add_argument("--project", type=str, **common)
    up.add_argument("--camera", type=int, default=0)
    up.add_argument("--width", type=int, default=1920)
    up.add_argument("--height", type=int, default=1080)
    up.add_argument("--interval", type=float, default=3.0)
    up.add_argument("--motion-gate", action="store_true")
    up.add_argument("--batch-name", type=str, default=None)
    up.add_argument("--split", type=str, default="train", choices=["train", "valid", "test"])
    up.set_defaults(func=cmd_upload)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
