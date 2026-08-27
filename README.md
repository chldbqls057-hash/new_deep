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
detector.py    프레임 1장 처리 파이프라인 (움직임+YOLO+추적). main.py 전용
main.py        실시간 탐지 CLI (motion/yolo/hybrid, cv2 창)
dataset.py     Roboflow 다운로드 / 실시간 업로드 (download, upload 서브커맨드)
train.py       YOLOv11 학습
detect.py      학습된 모델로 이미지/폴더 추론
petri.py       페트리디쉬(접시) 원 검출/마스크 (자동 Hough + 수동 지정)
baseline.py    빈 여과지 기준영상 캡처 + 기준영상 차분 탐지
separation.py  접촉(뭉친) 개체 자동 분리 (watershed)
activity_tracker.py  ID 추적 + 활동/관찰 중/사멸 의심 상태 판정
experiment_processor.py  위 4개를 묶은 여과지 실험 판독 파이프라인. app.py 전용
app.py         흰개미 여과지 실험 활동 판독 UI (카메라 미리보기가 같은 창에 표시됨)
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
> **중요 — 학습 영상과 실제 사용 환경을 반드시 맞추세요.** 기존 `models/best.pt`는 여과지를
> 나무 책상 위에 평평하게 놓고 찍은 영상(`TermiteMovementTest.mp4`) 한 편에서만 뽑은 프레임
> 261장으로 학습되어 있어, mAP는 99%대로 매우 높지만 이건 "같은 영상 안에서" 잘 맞을 뿐입니다.
> **실제로 쓸 페트리디쉬 + 오즈모 카메라 + 조명 조건**에서 새로 촬영하지 않으면, 다른 배경
> (둥근 접시, 다른 조명·색온도·거리)에서는 잘 인식하지 못할 수 있습니다. 아래 업로드도
> 실제 배포 세팅 그대로 진행하세요.

- 카메라 화면을 실시간으로 자동 업로드 (움직임 있을 때만):
  ```powershell
  python dataset.py upload --workspace <워크스페이스명> --project <프로젝트명> --motion-gate
  ```
  - **정지해 있는(죽은) 개체도 인식해야** 하므로 `--motion-gate` 없이 몇 프레임은 따로
    `s` 키로 수동 업로드해서, 가만히 있는 흰개미도 라벨링 데이터에 포함시키세요.
  - 하루에 몰아서 한 번만 찍지 말고, **조명/시간대를 다르게 해서 여러 세션**에 걸쳐 촬영하면
    모델이 특정 조명색에 과적합되는 것을 막을 수 있습니다.
- Roboflow 사이트에서 흰개미 **개체 하나하나**에 박스 라벨링 (Smart Polygon/Label Assist로 빠르게)
- Generate → Version 생성 후 다운로드:
  ```powershell
  python dataset.py download --workspace <워크스페이스명> --project <프로젝트명> --version 1
  ```
- 재학습: `python train.py --data roboflow_dataset/data.yaml --model yolo11n.pt --epochs 100`
  후 `models/best.pt`를 새 가중치로 교체 (기존 가중치를 유지하고 싶으면 다른 이름으로 저장해
  `app.py`의 "YOLO 가중치(.pt)"에서 "찾아보기"로 새 파일을 선택해도 됩니다).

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
- `--zoom 2.0 --sharpen --clahe`: 화질 보정 (`--zoom`은 시작 배율이며, 실행 중 `+`/`-` 키로 1.0~4.0x 사이에서 실시간 조절 가능)
- `--infer-every 3`: CPU에서 부하 조절
- `q` 종료, `s` 스크린샷, `+`/`-` 줌 조절

## UI로 실행 — 흰개미 여과지 실험 활동 판독
`run_ui.bat` 더블클릭 (또는 `python app.py`) → 페트리디쉬(여과지) 위 흰개미의
**활동(초록) / 관찰 중(노랑) / 사멸 의심(빨강)** 을 자동 판정하는 전용 판독 창이 열립니다.

사용 순서:
1. **1. 오즈모 카메라**: 카메라 번호 선택 → 연결. 필요하면 디지털 확대 후 미리보기를 마우스로
   끌어서 위치를 맞춥니다. 화면이 어둡거나 흐리면 "명암 대비 향상(CLAHE)"·"선명하게(샤프닝)"를
   켜세요 (CLAHE는 기본 켜짐).
2. **2. 페트리디쉬 설정**: 접시 경계를 "자동 원 검출"하거나, 안 맞으면 "수동 지정" 버튼을 누른 뒤
   미리보기에서 접시 중심부터 가장자리까지 드래그.
3. **3. 탐지 방식**: 기본값은 **딥러닝(YOLO)** — `train.py`로 학습해 `models/best.pt`에 저장한
   흰개미 전용 가중치를 그대로 사용합니다(경로가 다르면 "찾아보기"로 지정). "기준영상 차분"이나
   "차분 + YOLO"(둘 다 병행)로 바꿀 수도 있는데, 차분 계열을 쓰려면 **흰개미 투입 전**에
   "2. 페트리디쉬 설정"의 "빈 여과지 기준영상 30프레임 촬영"으로 배경을 먼저 찍어둬야 합니다
   (이후 카메라·조명·접시 위치 고정). YOLO만 쓸 때는 기준영상이 필요 없습니다.
   화면에 박스가 안 뜨면 **"YOLO 진단"** 버튼으로 지금 화면의 원시 신뢰도를 실행 로그에서
   확인하세요 — "0건"이면 화면이 학습 데이터와 너무 달라서 아예 흰개미로 안 보이는 것이고,
   "신뢰도는 있는데 낮음"이면 "YOLO 신뢰도" 값을 낮추면 됩니다.
4. **4. 판독 설정**: 사멸 판정까지 걸리는 무이동 시간, 개체 면적 범위, 접촉 개체 자동 분리 등을
   조정하고 "설정 적용" → "분석 시작".
5. **실시간 판독** 표에서 활동/관찰/사멸 의심 개체 수를 실시간으로 확인하고,
   **5. 실험 기록**에서 판독 영상(mp4)과 상태 로그(csv)를 저장하거나 현재 화면을 캡처할 수 있습니다.

YOLO는 정지해 있는 개체도 모양만으로 계속 인식하므로, 움직이지 않아도 검출은 되고 그 위에서
무이동 시간이 쌓이면 "사멸 의심"으로 판정됩니다 (탐지 자체가 안 되는 게 아님).

이 판독 로직(페트리디쉬 검출, 기준영상 차분/YOLO 검출, 접촉개체 분리, 무이동시간 기반 사멸 판정)은
`petri.py` / `baseline.py` / `separation.py` / `activity_tracker.py` / `experiment_processor.py`에
있고, YOLO 추론은 기존 `yolo_model.py`(main.py와 공용)를 그대로 재사용합니다.

일반 YOLO/움직임 실시간 탐지(박스+ID만 표시, 사멸 판정 없음)와 Roboflow 실시간 업로드는 이
UI에는 없고, 아래처럼 터미널에서 `main.py` / `dataset.py`로 그대로 사용할 수 있습니다.

## 참고
- 흰개미는 매우 작아서 근접(매크로) 촬영이 정확도에 가장 큰 영향을 줍니다.
- 군체(여러 마리)가 겹쳐 있어도 **개체별로 박스**를 그려야 합니다 (군체 전체를 하나로 묶지 마세요).
- API 키, 워크스페이스명 등은 채팅에 붙여넣지 말고 `.env`나 본인 터미널에만 입력하세요.
#   n e w _ d e e p  
 #   p h o n e - r e c o r d i n g - v i d e o  
 