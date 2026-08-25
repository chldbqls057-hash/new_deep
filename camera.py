"""카메라 연결 (오스모 등 USB 웹캠 모드 대응). Windows에서는 CAP_DSHOW 백엔드가 가장 안정적."""
import cv2


def probe_devices(max_index: int = 10):
    """0 ~ max_index-1 번 인덱스를 열어보고, 실제로 프레임을 주는 장치만 반환."""
    found = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                found.append((idx, w, h))
            cap.release()
    return found


class Camera:
    """cv2.VideoCapture를 감싸는 얇은 래퍼."""

    def __init__(self, index: int, width: int = 1920, height: int = 1080, fps: int = 30):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"카메라 인덱스 {index}를 열 수 없습니다. "
                "오스모가 USB 웹캠 모드로 연결되어 있는지 확인하고, probe_devices()로 인덱스를 다시 확인하세요."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


if __name__ == "__main__":
    print("카메라 검색 중...")
    devices = probe_devices()
    if not devices:
        print("사용 가능한 카메라가 없습니다. 오스모가 USB 웹캠 모드로 연결됐는지 확인하세요.")
    else:
        for idx, w, h in devices:
            print(f"  인덱스 {idx}: {w}x{h}")
