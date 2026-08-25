# 흰개미 실시간 탐지 시스템 (Osmo 카메라 + YOLOv11, Windows)

DJI Osmo를 USB 웹캠 모드로 연결해 흰개미 움직임을 실시간 인식하고,
YOLOv11(ultralytics)로 개체를 탐지/추적합니다. 학습 데이터는 Roboflow로 관리합니다.

## 폴더 구조
```
camera.py      카메라 연결 (USB 웹캠)
enhance.py     디지털 줌 / 샤프닝 / CLAHE 화질 보정
motion.py      움직임 기반 탐지 (모델 불필요)
yolo_model.py  YOLOv11 로드/추론
tracker.py     개체별 ID 추적 (중심점 기반)
main.py        실시간 탐지 메인 (motion/yolo/hybrid)
dataset.py     Roboflow 다운로드 / 실시간 업로드 (download, upload 서브커맨드)
train.py       YOLOv11 학습
detect.py      학습된 모델로 이미지/폴더 추론
app.py         제어 패널 UI
run_ui.bat     app.py 더블클릭 실행
data.yaml      (참고용) 로컬 데이터셋 학습 설정
models/        학습된 가중치(best.pt) 보관
logs/          탐지 로그, 스크린샷, 녹화본
```

## 1. 환경 설치
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
GPU(NVIDIA) 있으면 https://pytorch.org/get-started/locally/ 에서 CUDA 버전 torch로 설치하면 더 빠릅니다.

## 2. 오스모 카메라 연결
USB-C로 연결 → 카메라에서 USB 모드를 "웹캠(Webcam/UVC)"으로 설정 → 인덱스 확인:
```powershell
python camera.py
```

## 3. Roboflow API 키 설정 (한 번만)
```powershell
copy .env.example .env
```
`.env` 파일을 열어 `ROBOFLOW_API_KEY=본인의_API_키` 로 수정 후 저장. 이후 모든 스크립트가 자동으로 이 키를 사용합니다.

## 4. 바로 실행해보기 (모델 없이)
```powershell
python main.py --camera 0 --mode motion
```

## 5. Roboflow로 학습 데이터 만들기
- 카메라 화면을 실시간으로 자동 업로드 (움직임 있을 때만):
  ```powershell
  python dataset.py upload --workspace <워크스페이스명> --project <프로젝트명> --motion-gate
  ```
- Roboflow 사이트에서 흰개미 **개체 하나하나**에 박스 라벨링 (Smart Polygon/Label Assist로 빠르게)
- Generate → Version 생성 후 다운로드:
  ```powershell
  python dataset.py download --workspace <워크스페이스명> --project <프로젝트명> --version 1
  ```

## 6. 학습
```powershell
python train.py --data roboflow_dataset/data.yaml --model yolo11n.pt --epochs 100
copy runs\detect\termite\weights\best.pt models\best.pt
```

## 7. 결과 확인 / 실시간 탐지
```powershell
python detect.py --weights models/best.pt --source roboflow_dataset/test/images
python main.py --camera 0 --mode hybrid --weights models/best.pt
```
- `--zoom 2.0 --sharpen --clahe`: 화질 보정
- `--infer-every 3`: CPU에서 부하 조절
- `q` 종료, `s` 스크린샷

## UI로 실행
`run_ui.bat` 더블클릭 → 카메라/모드/화질/Roboflow 업로드까지 전부 버튼으로 제어.

## 참고
- 흰개미는 매우 작아서 근접(매크로) 촬영이 정확도에 가장 큰 영향을 줍니다.
- 군체(여러 마리)가 겹쳐 있어도 **개체별로 박스**를 그려야 합니다 (군체 전체를 하나로 묶지 마세요).
- API 키, 워크스페이스명 등은 채팅에 붙여넣지 말고 `.env`나 본인 터미널에만 입력하세요.
