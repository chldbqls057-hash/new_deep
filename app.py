"""
흰개미 탐지 제어 패널 (UI).

터미널 명령어 없이 버튼으로 카메라 선택, 모드 선택, 화질 보정, 시작/중지,
Roboflow 실시간 업로드까지 제어. 실제 작업은 main.py / dataset.py를 별도 프로세스로 실행해서 담당.

실행: python app.py  (또는 run_ui.bat 더블클릭)
"""
import csv
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from dotenv import load_dotenv

from camera import probe_devices

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "logs", "detections.csv")
NO_WINDOW = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0


class TermiteApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("흰개미 실시간 탐지 제어 패널")
        self.root.geometry("560x760")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.detect_proc: subprocess.Popen | None = None
        self.upload_proc: subprocess.Popen | None = None
        self.output_queue: "queue.Queue[str]" = queue.Queue()

        self._build_ui()
        self._refresh_cameras()
        self._poll_output()
        self._poll_status()

    # ---------- UI ----------
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}

        cam_frame = ttk.LabelFrame(self.root, text="카메라")
        cam_frame.pack(fill="x", **pad)
        self.camera_var = tk.StringVar()
        self.camera_combo = ttk.Combobox(cam_frame, textvariable=self.camera_var, state="readonly", width=30)
        self.camera_combo.grid(row=0, column=0, padx=6, pady=6)
        ttk.Button(cam_frame, text="새로고침", command=self._refresh_cameras).grid(row=0, column=1, padx=6)

        mode_frame = ttk.LabelFrame(self.root, text="탐지 모드")
        mode_frame.pack(fill="x", **pad)
        self.mode_var = tk.StringVar(value="hybrid")
        for i, (val, label) in enumerate([
            ("motion", "움직임만 (모델 불필요)"),
            ("yolo", "YOLO만 (학습된 모델 필요)"),
            ("hybrid", "움직임 + YOLO (기본값)"),
        ]):
            ttk.Radiobutton(mode_frame, text=label, value=val, variable=self.mode_var).grid(
                row=0, column=i, padx=6, pady=6, sticky="w"
            )

        weights_frame = ttk.LabelFrame(self.root, text="YOLO 가중치 (.pt)")
        weights_frame.pack(fill="x", **pad)
        self.weights_var = tk.StringVar(value=os.path.join("models", "best.pt"))
        ttk.Entry(weights_frame, textvariable=self.weights_var, width=45).grid(row=0, column=0, padx=6, pady=6)
        ttk.Button(weights_frame, text="찾아보기", command=self._browse_weights).grid(row=0, column=1, padx=6)

        param_frame = ttk.LabelFrame(self.root, text="탐지 민감도")
        param_frame.pack(fill="x", **pad)
        ttk.Label(param_frame, text="최소 크기(px²)").grid(row=0, column=0, padx=6, pady=4, sticky="e")
        self.min_area_var = tk.StringVar(value="15")
        ttk.Entry(param_frame, textvariable=self.min_area_var, width=8).grid(row=0, column=1, padx=6)
        ttk.Label(param_frame, text="최대 크기(px²)").grid(row=0, column=2, padx=6, pady=4, sticky="e")
        self.max_area_var = tk.StringVar(value="5000")
        ttk.Entry(param_frame, textvariable=self.max_area_var, width=8).grid(row=0, column=3, padx=6)
        ttk.Label(param_frame, text="신뢰도(YOLO)").grid(row=1, column=0, padx=6, pady=4, sticky="e")
        self.conf_var = tk.StringVar(value="0.25")
        ttk.Entry(param_frame, textvariable=self.conf_var, width=8).grid(row=1, column=1, padx=6)
        self.record_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(param_frame, text="영상 녹화 (logs/에 저장)", variable=self.record_var).grid(
            row=1, column=2, columnspan=2, padx=6, sticky="w"
        )

        quality_frame = ttk.LabelFrame(self.root, text="화질 개선")
        quality_frame.pack(fill="x", **pad)
        ttk.Label(quality_frame, text="디지털 줌").grid(row=0, column=0, padx=6, pady=4, sticky="e")
        self.zoom_var = tk.DoubleVar(value=1.0)
        zoom_scale = ttk.Scale(quality_frame, from_=1.0, to=4.0, variable=self.zoom_var, orient="horizontal", length=150)
        zoom_scale.grid(row=0, column=1, padx=6, pady=4)
        self.zoom_label = ttk.Label(quality_frame, text="1.0x")
        self.zoom_label.grid(row=0, column=2, padx=4)
        zoom_scale.config(command=lambda v: self.zoom_label.config(text=f"{float(v):.1f}x"))
        self.sharpen_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(quality_frame, text="선명하게(샤프닝)", variable=self.sharpen_var).grid(
            row=1, column=0, columnspan=2, padx=6, pady=2, sticky="w"
        )
        self.clahe_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(quality_frame, text="명암 대비 향상(CLAHE)", variable=self.clahe_var).grid(
            row=1, column=2, columnspan=2, padx=6, pady=2, sticky="w"
        )

        control_frame = ttk.Frame(self.root)
        control_frame.pack(fill="x", **pad)
        self.start_btn = ttk.Button(control_frame, text="▶ 시작", command=self.start_detection)
        self.start_btn.pack(side="left", padx=6)
        self.stop_btn = ttk.Button(control_frame, text="■ 중지", command=self.stop_detection, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.status_label = ttk.Label(control_frame, text="상태: 중지됨", foreground="gray")
        self.status_label.pack(side="left", padx=16)

        upload_frame = ttk.LabelFrame(self.root, text="Roboflow 실시간 업로드 (학습 데이터 수집)")
        upload_frame.pack(fill="x", **pad)
        ttk.Label(upload_frame, text="워크스페이스").grid(row=0, column=0, padx=6, pady=4, sticky="e")
        self.rf_workspace_var = tk.StringVar()
        ttk.Entry(upload_frame, textvariable=self.rf_workspace_var, width=16).grid(row=0, column=1, padx=6)
        ttk.Label(upload_frame, text="프로젝트").grid(row=0, column=2, padx=6, pady=4, sticky="e")
        self.rf_project_var = tk.StringVar()
        ttk.Entry(upload_frame, textvariable=self.rf_project_var, width=16).grid(row=0, column=3, padx=6)
        ttk.Label(upload_frame, text="API 키").grid(row=1, column=0, padx=6, pady=4, sticky="e")
        self.rf_apikey_var = tk.StringVar(value=os.environ.get("ROBOFLOW_API_KEY", ""))
        ttk.Entry(upload_frame, textvariable=self.rf_apikey_var, width=30, show="*").grid(
            row=1, column=1, columnspan=2, padx=6, sticky="w"
        )
        ttk.Label(upload_frame, text="간격(초)").grid(row=1, column=3, padx=6, pady=4, sticky="e")
        self.rf_interval_var = tk.StringVar(value="3")
        ttk.Entry(upload_frame, textvariable=self.rf_interval_var, width=6).grid(row=1, column=4, padx=6)
        self.rf_motion_gate_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(upload_frame, text="움직임 있을 때만 업로드 (추천)", variable=self.rf_motion_gate_var).grid(
            row=2, column=0, columnspan=3, padx=6, pady=2, sticky="w"
        )
        self.upload_start_btn = ttk.Button(upload_frame, text="▶ 업로드 시작", command=self.start_upload)
        self.upload_start_btn.grid(row=3, column=0, padx=6, pady=6)
        self.upload_stop_btn = ttk.Button(upload_frame, text="■ 업로드 중지", command=self.stop_upload, state="disabled")
        self.upload_stop_btn.grid(row=3, column=1, padx=6, pady=6)
        self.upload_status_label = ttk.Label(upload_frame, text="상태: 중지됨", foreground="gray")
        self.upload_status_label.grid(row=3, column=2, columnspan=3, padx=6, sticky="w")

        stat_frame = ttk.LabelFrame(self.root, text="실시간 통계")
        stat_frame.pack(fill="x", **pad)
        self.stat_label = ttk.Label(stat_frame, text="활성 개체: -   누적 ID: -", font=("Segoe UI", 11, "bold"))
        self.stat_label.pack(padx=6, pady=6, anchor="w")

        log_frame = ttk.LabelFrame(self.root, text="실행 로그")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_text = tk.Text(log_frame, height=10, state="disabled", wrap="word")
        self.log_text.pack(fill="both", expand=True, padx=6, pady=6)

    # ---------- 카메라 ----------
    def _refresh_cameras(self):
        self._log("카메라 검색 중...")
        self.camera_combo["values"] = []
        threading.Thread(target=lambda: self.root.after(0, lambda d=probe_devices(): self._set_cameras(d)),
                          daemon=True).start()

    def _set_cameras(self, devices):
        if not devices:
            self._log("카메라를 찾지 못했습니다. 오스모가 USB 웹캠 모드로 연결됐는지 확인하세요.")
            return
        values = [f"인덱스 {idx} ({w}x{h})" for idx, w, h in devices]
        self.camera_combo["values"] = values
        self.camera_combo.current(0)
        self._log(f"카메라 {len(devices)}개 발견: {values}")

    def _browse_weights(self):
        path = filedialog.askopenfilename(title="YOLO 가중치 선택", filetypes=[("PyTorch weights", "*.pt"), ("모든 파일", "*.*")])
        if path:
            self.weights_var.set(os.path.relpath(path, BASE_DIR) if path.startswith(BASE_DIR) else path)

    def _selected_camera_index(self):
        val = self.camera_var.get()
        return val.split()[1] if val else None

    # ---------- 탐지 시작/중지 ----------
    def start_detection(self):
        if self.detect_proc is not None:
            messagebox.showinfo("안내", "이미 실행 중입니다.")
            return
        camera_index = self._selected_camera_index()
        if not camera_index:
            messagebox.showwarning("카메라 없음", "먼저 카메라를 새로고침해서 선택하세요.")
            return

        mode = self.mode_var.get()
        weights = self.weights_var.get().strip()
        if mode in ("yolo", "hybrid") and not os.path.exists(os.path.join(BASE_DIR, weights)):
            if not messagebox.askyesno("가중치 파일 없음", f"'{weights}' 가 없습니다. 움직임 탐지만 동작합니다. 계속할까요?"):
                return

        try:
            min_area = int(self.min_area_var.get())
            max_area = int(self.max_area_var.get())
            conf = float(self.conf_var.get())
        except ValueError:
            messagebox.showerror("입력 오류", "숫자를 입력하세요.")
            return

        args = [
            sys.executable, "main.py",
            "--camera", camera_index, "--mode", mode, "--weights", weights,
            "--conf", str(conf), "--min-area", str(min_area), "--max-area", str(max_area),
            "--zoom", str(self.zoom_var.get()),
        ]
        if self.sharpen_var.get():
            args.append("--sharpen")
        if self.clahe_var.get():
            args.append("--clahe")
        if self.record_var.get():
            import datetime
            os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
            args += ["--record", os.path.join("logs", f"record_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4")]

        self._log("실행: " + " ".join(args))
        try:
            self.detect_proc = subprocess.Popen(
                args, cwd=BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, creationflags=NO_WINDOW,
            )
        except Exception as e:
            messagebox.showerror("실행 실패", str(e))
            self.detect_proc = None
            return

        threading.Thread(target=self._pump, args=(self.detect_proc, ""), daemon=True).start()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_label.config(text="상태: 실행 중 (별도 창에서 영상 확인)", foreground="green")

    def stop_detection(self):
        self._terminate(self.detect_proc)
        self.detect_proc = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_label.config(text="상태: 중지됨", foreground="gray")

    # ---------- 업로드 시작/중지 ----------
    def start_upload(self):
        if self.upload_proc is not None:
            messagebox.showinfo("안내", "이미 업로드가 실행 중입니다.")
            return
        camera_index = self._selected_camera_index()
        if not camera_index:
            messagebox.showwarning("카메라 없음", "먼저 카메라를 새로고침해서 선택하세요.")
            return

        workspace = self.rf_workspace_var.get().strip()
        project = self.rf_project_var.get().strip()
        api_key = self.rf_apikey_var.get().strip()
        if not workspace or not project:
            messagebox.showwarning("입력 필요", "Roboflow 워크스페이스와 프로젝트명을 입력하세요.")
            return
        if not api_key:
            messagebox.showwarning("입력 필요", "Roboflow API 키를 입력하세요.")
            return
        try:
            interval = float(self.rf_interval_var.get())
        except ValueError:
            messagebox.showerror("입력 오류", "간격은 숫자로 입력해야 합니다.")
            return

        args = [
            sys.executable, "dataset.py", "upload",
            "--camera", camera_index, "--workspace", workspace, "--project", project,
            "--interval", str(interval),
        ]
        if self.rf_motion_gate_var.get():
            args.append("--motion-gate")

        self._log("업로드 실행: " + " ".join(a for a in args if a != api_key))
        env = os.environ.copy()
        env["ROBOFLOW_API_KEY"] = api_key
        try:
            self.upload_proc = subprocess.Popen(
                args, cwd=BASE_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, creationflags=NO_WINDOW,
            )
        except Exception as e:
            messagebox.showerror("실행 실패", str(e))
            self.upload_proc = None
            return

        threading.Thread(target=self._pump, args=(self.upload_proc, "[업로드] "), daemon=True).start()
        self.upload_start_btn.config(state="disabled")
        self.upload_stop_btn.config(state="normal")
        self.upload_status_label.config(text="상태: 업로드 중 (별도 창에서 확인)", foreground="green")

    def stop_upload(self):
        self._terminate(self.upload_proc)
        self.upload_proc = None
        self.upload_start_btn.config(state="normal")
        self.upload_stop_btn.config(state="disabled")
        self.upload_status_label.config(text="상태: 중지됨", foreground="gray")

    # ---------- 프로세스 공용 ----------
    def _terminate(self, proc):
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _pump(self, proc, prefix):
        if proc.stdout is None:
            return
        for line in proc.stdout:
            self.output_queue.put(prefix + line.rstrip())
        self.output_queue.put(prefix + "[프로세스 종료됨]")

    def _poll_output(self):
        try:
            while True:
                self._log(self.output_queue.get_nowait())
        except queue.Empty:
            pass
        self.root.after(200, self._poll_output)

    def _poll_status(self):
        if self.detect_proc is not None and self.detect_proc.poll() is not None:
            self._log(f"탐지 프로세스 종료 (exit {self.detect_proc.returncode})")
            self.detect_proc = None
            self.start_btn.config(state="normal")
            self.stop_btn.config(state="disabled")
            self.status_label.config(text="상태: 중지됨 (프로세스 종료)", foreground="red")

        if self.upload_proc is not None and self.upload_proc.poll() is not None:
            self._log(f"업로드 프로세스 종료 (exit {self.upload_proc.returncode})")
            self.upload_proc = None
            self.upload_start_btn.config(state="normal")
            self.upload_stop_btn.config(state="disabled")
            self.upload_status_label.config(text="상태: 중지됨 (프로세스 종료)", foreground="red")

        self._update_stats()
        self.root.after(1000, self._poll_status)

    def _update_stats(self):
        if not os.path.exists(LOG_PATH):
            return
        try:
            with open(LOG_PATH, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            if len(rows) >= 2:
                _, active, total, mode = rows[-1]
                self.stat_label.config(text=f"활성 개체: {active}   누적 ID: {total}   모드: {mode}")
        except Exception:
            pass

    def _log(self, msg: str):
        self.log_text.config(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def on_close(self):
        if self.detect_proc is not None or self.upload_proc is not None:
            if not messagebox.askyesno("종료 확인", "실행 중인 작업이 있습니다. 종료할까요?"):
                return
            self.stop_detection()
            self.stop_upload()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    TermiteApp(root)
    root.mainloop()
