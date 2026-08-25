"""학습된 YOLOv11 가중치로 이미지/폴더/영상을 추론하고 결과를 저장.

예: python detect.py --weights models/best.pt --source data/images/test
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="YOLOv11 흰개미 탐지 (이미지/폴더 추론)")
    p.add_argument("--weights", type=str, default="models/best.pt")
    p.add_argument("--source", type=str, required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--project", type=str, default=None, help="지정 안 하면 runs/detect/predict에 자동 저장")
    p.add_argument("--name", type=str, default="predict")
    args = p.parse_args()

    print(f"가중치 로드: {args.weights}")
    model = YOLO(args.weights)

    kwargs = dict(source=args.source, conf=args.conf, save=True, name=args.name)
    if args.project:
        kwargs["project"] = args.project
    results = model.predict(**kwargs)

    total = sum(len(r.boxes) for r in results)
    save_dir = results[0].save_dir if results else "?"
    print(f"\n총 {len(results)}개 이미지, {total}개 개체 탐지됨. 저장 위치: {save_dir}")


if __name__ == "__main__":
    main()
