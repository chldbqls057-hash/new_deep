"""
YOLOv11(ultralytics) 학습.

예: python train.py --data roboflow_dataset/data.yaml --model yolo11n.pt --epochs 100
--model: yolo11n.pt(nano, CPU 권장) < s < m < l < x. 처음 실행 시 자동 다운로드.
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="YOLOv11 흰개미 탐지 모델 학습")
    p.add_argument("--data", type=str, default="data.yaml")
    p.add_argument("--model", type=str, default="yolo11n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--project", type=str, default=None, help="지정 안 하면 runs/detect/termite에 자동 저장")
    p.add_argument("--name", type=str, default="termite")
    p.add_argument("--lr0", type=float, default=None,
                    help="초기 학습률 고정값. 지정 안 하면 ultralytics가 'auto'로 자동 선택 "
                         "(이미 수렴된 가중치를 짧게 파인튜닝할 땐 auto가 과할 수 있어 낮은 값을 "
                         "직접 주는 걸 권장, 예: 0.0005)")
    p.add_argument("--optimizer", type=str, default="auto",
                    help="auto/SGD/Adam/AdamW 등. lr0을 직접 줄 땐 SGD나 AdamW로 고정하는 걸 권장")
    p.add_argument("--freeze", type=int, default=None,
                    help="앞쪽 N개 레이어(백본)를 고정하고 나머지만 학습. 기존에 잘 학습된 체크포인트를 "
                         "짧게 파인튜닝할 때 신뢰도 붕괴를 줄이는 데 도움 (예: 10)")
    args = p.parse_args()

    print(f"모델 로드: {args.model}")
    model = YOLO(args.model)

    kwargs = dict(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                  batch=args.batch, device=args.device, name=args.name, optimizer=args.optimizer)
    if args.lr0 is not None:
        kwargs["lr0"] = args.lr0
    if args.freeze is not None:
        kwargs["freeze"] = args.freeze
    if args.project:
        kwargs["project"] = args.project

    print(f"학습 시작 -> {kwargs}")
    model.train(**kwargs)

    best_path = model.trainer.best
    print(f"\n학습 완료. 가중치: {best_path}")
    print(f'  copy "{best_path}" models\\best.pt')


if __name__ == "__main__":
    main()
