"""
흰개미 여과지 실험 활동 판독 (UI).

카메라를 연결하고, 페트리디쉬(여과지) 영역과 흰개미 투입 전 빈 기준영상을 설정한 뒤
"분석 시작"을 누르면 개체별로 활동/관찰 중/사멸 의심을 자동 판정해서 화면에 색으로 표시한다.

판정 파이프라인(petri.py -> baseline.py -> separation.py -> activity_tracker.py)은
experiment_processor.ExperimentProcessor 하나로 묶여 있고, 이 창의 백그라운드 스레드가
카메라 프레임마다 그 결과를 창 상단의 "카메라 미리보기"에 그대로 그려서 보여준다
(별도 cv2 창이 뜨지 않음).

일반 YOLO/움직임 실시간 탐지(main.py)와 Roboflow 업로드(dataset.py)는 이 UI와 별개로
터미널에서 그대로 사용할 수 있다 (README 참고).

실행: python app.py  (또는 run_ui.bat 더블클릭)
"""
import ctypes
import os
import queue
import threading
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import enhance
import petri
import yolo_model
from baseline import BaselineModel
from camera import Camera
from experiment_processor import ExperimentProcessor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAP_W, CAP_H = 1920, 1080  # 카메라 캡처 해상도 (오스모 기준)
PREVIEW_W = int(860 * 2.5)
PREVIEW_H = int(CAP_H * PREVIEW_W / CAP_W)

# ---- 다크 테마 색상 (카드형 레이아웃: 카드 배경 = 페이지 배경, 테두리 색으로만 구분) ----
BG = "#0f1218"
FIELD_BG = "#1a1f28"
FG = "#e7eaf0"
MUTED_FG = "#7c8494"
BORDER = "#242a35"
BTN_BG = "#1b202a"
BTN_ACTIVE = "#262d3a"
ACCENT = "#5b8cff"        # 주요 액션(연결/분석 시작/기록 시작) 강조색 — 상태색(초록/노랑/빨강)과 겹치지 않게 파랑 계열
ACCENT_ACTIVE = "#7ba3ff"
ACCENT_FG = "#ffffff"
GREEN = "#4ade80"
YELLOW = "#fbbf24"
RED = "#f87171"

FONT_FAMILY = "Noto Sans KR"
FONT_MONO = "Consolas"  # Cascadia Code의 "0"은 점이 찍혀 큰 숫자로 보면 알약처럼 보여서 Consolas 사용

# 탐지 방식: UI 표시용 라벨 <-> experiment_processor.ExperimentProcessor의 mode 키
MODE_LABELS = {"yolo": "딥러닝(YOLO)", "diff": "기준영상 차분", "hybrid": "차분 + YOLO"}
MODE_KEYS = {v: k for k, v in MODE_LABELS.items()}


class TermiteApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("흰개미 여과지 실험 활동 판독")
        self.root.geometry("2650x1550")
        self.root.minsize(1180, 760)
        try:
            self.root.state("zoomed")  # 화면보다 커질 수 있어 최대화로 시작 (작은 모니터에서도 창 전체가 보이게)
        except tk.TclError:
            pass
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # ---- 카메라/캡처 상태 ----
        self.cam = None
        self.cam_thread: threading.Thread | None = None
        self.cam_stop_event = threading.Event()
        self.frame_queue: "queue.Queue" = queue.Queue(maxsize=1)
        self.counts_queue: "queue.Queue" = queue.Queue(maxsize=1)
        self.current_photo = None
        self.last_raw_frame = None       # 줌/팬 적용된 원본(탐지 전) 프레임 - 기준영상/원 검출용
        self.last_display_frame = None   # 현재 화면에 보이는 프레임 - 스크린샷용
        self.pan_center = [CAP_W / 2, CAP_H / 2]

        # ---- 페트리디쉬 / 기준영상 / 판독 파이프라인 ----
        self.petri_circle = None
        self.baseline = BaselineModel()
        self.baseline_request = {"active": False, "frames": [], "target": 30}
        self.processor: ExperimentProcessor | None = None
        self.analyzing = False

        # ---- 캔버스 드래그 상호작용 ----
        self.interaction_mode = "pan"  # "pan" | "petri_manual"
        self._drag_start = None
        self._petri_preview_id = None

        # ---- 실험 기록 ----
        self.record_active = False
        self.record_writer = None
        self.record_csv = None
        self._record_frame_i = 0

        self._setup_dark_style()
        self._try_dark_titlebar()
        self._build_ui()
        self._refresh_ready_caption()
        self._poll_preview()

    # ---------- 스타일 ----------
    def _setup_dark_style(self):
        self.root.configure(bg=BG)
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=BG, foreground=FG, fieldbackground=FIELD_BG,
                         bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                         font=(FONT_FAMILY, 10))
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=FG, font=(FONT_FAMILY, 10))
        style.configure("Muted.TLabel", background=BG, foreground=MUTED_FG, font=(FONT_FAMILY, 9))
        style.configure("TButton", background=BTN_BG, foreground=FG, bordercolor=BORDER,
                         focusthickness=0, padding=(10, 6), font=(FONT_FAMILY, 10))
        style.map("TButton", background=[("active", BTN_ACTIVE), ("disabled", "#161a21")],
                  foreground=[("disabled", MUTED_FG)])
        style.configure("Accent.TButton", background=ACCENT, foreground=ACCENT_FG, bordercolor=ACCENT,
                         focusthickness=0, padding=(10, 6), font=(FONT_FAMILY, 10, "bold"))
        style.map("Accent.TButton", background=[("active", ACCENT_ACTIVE), ("disabled", BTN_BG)],
                  foreground=[("disabled", MUTED_FG)])
        # 버튼 3개가 한 줄에 나란히 들어가는 좁은 자리용 (일반 TButton보다 여백을 줄임)
        style.configure("Compact.TButton", background=BTN_BG, foreground=FG, bordercolor=BORDER,
                         focusthickness=0, padding=(4, 6), font=(FONT_FAMILY, 10))
        style.map("Compact.TButton", background=[("active", BTN_ACTIVE)])
        style.configure("CompactAccent.TButton", background=ACCENT, foreground=ACCENT_FG, bordercolor=ACCENT,
                         focusthickness=0, padding=(4, 6), font=(FONT_FAMILY, 10, "bold"))
        style.map("CompactAccent.TButton", background=[("active", ACCENT_ACTIVE)])
        style.configure("TCheckbutton", background=BG, foreground=FG, font=(FONT_FAMILY, 10))
        style.map("TCheckbutton", background=[("active", BG)])
        style.configure("TSpinbox", fieldbackground=FIELD_BG, foreground=FG, background=FIELD_BG,
                         arrowcolor=FG, bordercolor=BORDER, font=(FONT_FAMILY, 10))
        style.configure("TEntry", fieldbackground=FIELD_BG, foreground=FG, insertcolor=FG,
                         bordercolor=BORDER, font=(FONT_FAMILY, 10))
        style.configure("TCombobox", fieldbackground=FIELD_BG, foreground=FG, background=FIELD_BG,
                         arrowcolor=FG, bordercolor=BORDER, font=(FONT_FAMILY, 10))
        style.map("TCombobox", fieldbackground=[("readonly", FIELD_BG)], foreground=[("readonly", FG)])
        style.configure("Vertical.TScrollbar", background=BTN_BG, troughcolor=BG, bordercolor=BORDER, arrowcolor=FG)
        self.root.option_add("*TCombobox*Listbox.background", FIELD_BG)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", BTN_ACTIVE)
        self.root.option_add("*TCombobox*Listbox.font", (FONT_FAMILY, 10))
        self.root.option_add("*Font", (FONT_FAMILY, 10))

    def _try_dark_titlebar(self):
        """Windows 11 타이틀바를 다크 모드로 (실패해도 무해하게 무시)."""
        try:
            self.root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            value = ctypes.c_int(1)
            for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (버전별로 20 또는 19)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(value), ctypes.sizeof(value))
        except Exception:
            pass

    def _card(self, parent, index, title):
        """번호 배지 + 제목 헤더가 있는 카드형 섹션을 만들고, 내용을 채울 본문 프레임을 돌려준다."""
        outer = tk.Frame(parent, bg=BG, highlightthickness=1, highlightbackground=BORDER,
                          highlightcolor=BORDER, bd=0)
        outer.pack(fill="x", padx=8, pady=6)

        header = tk.Frame(outer, bg=BG)
        header.pack(fill="x", padx=14, pady=(12, 8))
        if index:
            tk.Label(header, text=index, bg=BG, fg=ACCENT, font=(FONT_MONO, 11, "bold")).pack(side="left")
            tk.Label(header, text="  " + title, bg=BG, fg=FG, font=(FONT_FAMILY, 11, "bold")).pack(side="left")
        else:
            tk.Label(header, text=title, bg=BG, fg=FG, font=(FONT_FAMILY, 11, "bold")).pack(side="left")

        tk.Frame(outer, bg=BORDER, height=1).pack(fill="x")

        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=(10, 14))
        return body

    # ---------- UI 구성 ----------
    def _build_ui(self):
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=0)
        self.root.grid_rowconfigure(1, weight=1)

        title_box = tk.Frame(self.root, bg=BG)
        title_box.grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(14, 8))
        tk.Label(title_box, text="흰개미 여과지 실험 활동 판독", bg=BG, fg=FG,
                 font=(FONT_FAMILY, 18, "bold")).pack(anchor="w")
        tk.Label(title_box, text="Termite Filter-Paper Activity Reader", bg=BG, fg=MUTED_FG,
                 font=(FONT_MONO, 9)).pack(anchor="w")

        left_outer = ttk.Frame(self.root)
        left_outer.grid(row=1, column=0, sticky="nsew", padx=(14, 8), pady=(0, 12))
        left_scroll = self._scrollable_area(left_outer)
        self._build_left(left_scroll)

        right_outer = ttk.Frame(self.root, width=430)
        right_outer.grid(row=1, column=1, sticky="ns", padx=(0, 14), pady=(0, 12))
        right_outer.grid_propagate(False)
        right_scroll = self._scrollable_area(right_outer, width=412)
        self._build_right(right_scroll)

    def _scrollable_area(self, outer, width=None):
        """outer 안에 세로 스크롤 가능한 영역을 만들고, 내용을 채울 프레임을 돌려준다.
        (좌측 미리보기 열·우측 설정 열 둘 다 화면보다 내용이 길어질 수 있어 공용으로 사용)"""
        kwargs = {"width": width} if width else {}
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0, **kwargs)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        scroll = ttk.Frame(canvas)
        scroll_win = canvas.create_window((0, 0), window=scroll, anchor="nw", **kwargs)
        scroll.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(scroll_win, width=e.width))

        def _wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
        return scroll

    def _build_left(self, parent):
        video_frame = tk.Frame(parent, bg="#05060a", highlightthickness=1, highlightbackground=BORDER,
                                highlightcolor=BORDER, bd=0)
        video_frame.pack(anchor="nw")
        self.canvas = tk.Canvas(video_frame, width=PREVIEW_W, height=PREVIEW_H, bg="#05060a",
                                 highlightthickness=0, bd=0)
        self.canvas.pack()
        placeholder = Image.new("RGB", (PREVIEW_W, PREVIEW_H), color="#05060a")
        self.current_photo = ImageTk.PhotoImage(placeholder)
        self.canvas_image_id = self.canvas.create_image(0, 0, anchor="nw", image=self.current_photo)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        self.caption_label = tk.Label(
            parent, text="카메라를 연결하고 페트리디쉬 영역과 빈 기준영상을 설정하세요.",
            bg=BG, fg=YELLOW, font=(FONT_FAMILY, 10), wraplength=PREVIEW_W, justify="left", anchor="w",
        )
        self.caption_label.pack(anchor="w", pady=(10, 8))

        legend = tk.Frame(parent, bg=BG)
        legend.pack(anchor="w")
        for text, color in (("● 활동", GREEN), ("● 관찰 중", YELLOW), ("● 사멸 의심", RED)):
            tk.Label(legend, text=text, bg=BG, fg=color, font=(FONT_FAMILY, 10, "bold")).pack(
                side="left", padx=(0, 18)
            )

        self._build_log_section(parent)

    def _build_right(self, scroll):
        self._build_camera_section(scroll)
        self._build_petri_section(scroll)
        self._build_detect_mode_section(scroll)
        self._build_settings_section(scroll)
        self._build_stats_section(scroll)
        self._build_record_section(scroll)

    def _section_row(self, parent, row, label_text):
        ttk.Label(parent, text=label_text).grid(row=row, column=0, padx=(10, 6), pady=5, sticky="w")

    # ---- 1. 오즈모 카메라 ----
    def _build_camera_section(self, parent):
        f = self._card(parent, "01", "오즈모 카메라")
        f.grid_columnconfigure(1, weight=1)

        self._section_row(f, 0, "카메라 번호")
        cam_box = ttk.Frame(f)
        cam_box.grid(row=0, column=1, padx=(0, 10), pady=5, sticky="e")
        self.cam_index_var = tk.IntVar(value=0)
        ttk.Spinbox(cam_box, textvariable=self.cam_index_var, from_=0, to=9, width=5).pack(side="left")
        self.cam_connect_btn = ttk.Button(cam_box, text="연결", command=self._toggle_camera, style="Accent.TButton")
        self.cam_connect_btn.pack(side="left", padx=(6, 0))

        self.cam_status_label = ttk.Label(f, text="카메라 미연결", foreground=MUTED_FG)
        self.cam_status_label.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="w")

        self._section_row(f, 2, "디지털 확대")
        zoom_box = ttk.Frame(f)
        zoom_box.grid(row=2, column=1, padx=(0, 10), pady=5, sticky="e")
        self.zoom_var = tk.DoubleVar(value=1.0)
        ttk.Spinbox(zoom_box, textvariable=self.zoom_var, from_=1.0, to=4.0, increment=0.1,
                    format="%.1f", width=6).pack(side="left")
        ttk.Label(zoom_box, text="x").pack(side="left", padx=(2, 6))
        ttk.Button(zoom_box, text="화면 중앙", command=self._center_view).pack(side="left")

        quality_box = ttk.Frame(f)
        quality_box.grid(row=3, column=0, columnspan=2, pady=(0, 4), sticky="w")
        self.clahe_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(quality_box, text="명암 보정(CLAHE)", variable=self.clahe_var).pack(side="left")
        self.sharpen_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(quality_box, text="샤프닝", variable=self.sharpen_var).pack(side="left", padx=(12, 0))

        ttk.Label(
            f, text="어둡거나 흐리게 보이면 위 화질 보정을 켜세요. 확대한 영상은 마우스로 끌어 "
                    "이동합니다. 확대 위치를 먼저 정한 뒤 페트리디쉬를 설정하세요.",
            style="Muted.TLabel", wraplength=360, justify="left",
        ).grid(row=4, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="w")

    # ---- 2. 페트리디쉬 설정 ----
    def _build_petri_section(self, parent):
        f = self._card(parent, "02", "페트리디쉬 설정")

        btn_row = ttk.Frame(f)
        btn_row.pack(fill="x", pady=(0, 6))
        ttk.Button(btn_row, text="자동 원 검출", command=self._auto_detect_petri, style="Compact.TButton").pack(
            side="left", expand=True, fill="x", padx=(0, 4)
        )
        self.manual_petri_btn = ttk.Button(btn_row, text="수동 지정", command=self._toggle_manual_petri,
                                            style="Compact.TButton")
        self.manual_petri_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        ttk.Button(f, text="빈 여과지 기준영상 30프레임 촬영", command=self._start_baseline_capture).pack(
            fill="x", pady=(0, 6)
        )

        ttk.Label(
            f, text="흰개미 투입 전에 촬영합니다. 이후 카메라·조명·접시 위치를 변경하지 마세요.",
            style="Muted.TLabel", wraplength=360, justify="left",
        ).pack(anchor="w")

    # ---- 3a. 탐지 방식 (학습된 YOLO / 기준영상 차분) ----
    def _build_detect_mode_section(self, parent):
        f = self._card(parent, "03", "탐지 방식")
        f.grid_columnconfigure(1, weight=1)

        self._section_row(f, 0, "탐지 방식")
        self.detect_mode_var = tk.StringVar(value=MODE_LABELS["yolo"])
        mode_combo = ttk.Combobox(f, textvariable=self.detect_mode_var, values=list(MODE_LABELS.values()),
                                   state="readonly", width=14)
        mode_combo.grid(row=0, column=1, padx=(0, 10), pady=5, sticky="e")
        mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_ready_caption())

        self._section_row(f, 1, "YOLO 가중치(.pt)")
        weights_box = ttk.Frame(f)
        weights_box.grid(row=1, column=1, padx=(0, 10), pady=5, sticky="e")
        self.weights_var = tk.StringVar(value=os.path.join("models", "best.pt"))
        ttk.Entry(weights_box, textvariable=self.weights_var, width=16).pack(side="left")
        ttk.Button(weights_box, text="찾아보기", command=self._browse_weights).pack(side="left", padx=(4, 0))

        self.yolo_conf_var = tk.DoubleVar(value=0.25)
        self._section_row(f, 2, "YOLO 신뢰도")
        ttk.Spinbox(f, textvariable=self.yolo_conf_var, from_=0.05, to=1.0, increment=0.05, format="%.2f",
                    width=10).grid(row=2, column=1, padx=(0, 10), pady=5, sticky="e")

        ttk.Button(f, text="YOLO 진단 (신뢰도 확인)", command=self._diagnose_yolo).grid(
            row=3, column=0, columnspan=2, pady=(3, 0), sticky="ew"
        )

    def _diagnose_yolo(self):
        """지금 보이는 화면을 임계값 없이(0.001) 돌려서 상위 신뢰도들을 실행 로그에 남긴다.
        '아예 안 잡히는지'와 '잡히긴 하는데 임계값(YOLO 신뢰도)에 못 미치는지'를 구분하기 위한 진단 도구."""
        if self.last_raw_frame is None:
            messagebox.showinfo("안내", "먼저 카메라를 연결하세요.")
            return
        weights = self.weights_var.get().strip()
        weights_path = os.path.join(BASE_DIR, weights) if not os.path.isabs(weights) else weights
        if not os.path.exists(weights_path):
            messagebox.showerror("가중치 없음", f"파일을 찾을 수 없습니다: {weights_path}")
            return

        frame = self.last_raw_frame.copy()
        self._log(f"[YOLO 진단] {weights_path} 로 현재 화면 분석 중...")
        threading.Thread(target=self._diagnose_yolo_worker, args=(frame, weights_path), daemon=True).start()

    def _diagnose_yolo_worker(self, frame, weights_path):
        try:
            model = yolo_model.load(weights_path)
            raw = yolo_model.detect(model, frame, conf=0.001)  # 임계값을 최대한 낮춰 원시 결과 전부 확인
        except Exception as e:
            self._log_threadsafe(f"[YOLO 진단] 실패: {e}")
            return

        if not raw:
            self._log_threadsafe("[YOLO 진단] conf=0.001 로도 검출이 0건입니다 -> 화면에서 '흰개미처럼' 보이는 "
                                  "부분이 전혀 없다는 뜻. 학습 영상과 화면이 많이 다르거나(조명/각도/거리), "
                                  "실제로 화면에 흰개미가 없을 가능성이 큽니다.")
            return

        raw.sort(key=lambda b: b[5], reverse=True)
        top = raw[:5]
        conf_str = ", ".join(f"{b[5]:.2f}" for b in top)
        cur_thresh = self.yolo_conf_var.get()
        self._log_threadsafe(
            f"[YOLO 진단] 원시 검출 {len(raw)}건, 상위 신뢰도: {conf_str}  (현재 임계값: {cur_thresh:.2f})"
        )
        if top[0][5] < cur_thresh:
            self._log_threadsafe(
                "[YOLO 진단] -> 뭔가 찾긴 하는데 신뢰도가 낮아서 임계값에 걸러지고 있습니다. "
                "'YOLO 신뢰도'를 낮추거나(예: 0.10), 조명/초점/거리를 학습 영상과 비슷하게 맞춰보세요."
            )
        else:
            self._log_threadsafe(
                "[YOLO 진단] -> 임계값은 통과합니다. 그런데도 화면에 박스가 안 보였다면 페트리디쉬 "
                "영역(마스크) 밖으로 잡혔을 수 있으니 페트리디쉬 설정을 확인하세요."
            )

    def _browse_weights(self):
        path = filedialog.askopenfilename(title="YOLO 가중치 선택",
                                           filetypes=[("PyTorch weights", "*.pt"), ("모든 파일", "*.*")])
        if path:
            self.weights_var.set(os.path.relpath(path, BASE_DIR) if path.startswith(BASE_DIR) else path)

    # ---- 3b. 판독 설정 ----
    def _build_settings_section(self, parent):
        f = self._card(parent, "04", "판독 설정")
        f.grid_columnconfigure(1, weight=1)

        def spin_row(row, label, var, **kw):
            self._section_row(f, row, label)
            ttk.Spinbox(f, textvariable=var, width=10, **kw).grid(row=row, column=1, padx=(0, 10), pady=5,
                                                                    sticky="e")

        self.death_seconds_var = tk.IntVar(value=300)
        spin_row(0, "사멸 의심 무이동 시간(초)", self.death_seconds_var, from_=10, to=3600, increment=10)

        self.min_area_var = tk.IntVar(value=60)
        spin_row(1, "개체 최소 면적(px²)", self.min_area_var, from_=1, to=100000, increment=1)

        self.max_area_var = tk.IntVar(value=2500)
        spin_row(2, "개체 최대 면적(px²)", self.max_area_var, from_=1, to=500000, increment=10)

        self.diff_thresh_var = tk.IntVar(value=35)
        spin_row(3, "기준영상 차이값", self.diff_thresh_var, from_=1, to=255, increment=1)

        self._section_row(f, 4, "점 잡음 제거 강도")
        self.denoise_var = tk.StringVar(value="5")
        ttk.Combobox(f, textvariable=self.denoise_var, values=["1", "3", "5", "7", "9"], state="readonly",
                     width=8).grid(row=4, column=1, padx=(0, 10), pady=5, sticky="e")

        self.link_dist_var = tk.DoubleVar(value=48.00)
        spin_row(5, "ID 연결 최대거리(px)", self.link_dist_var, from_=1.0, to=500.0, increment=0.5, format="%.2f")

        self.move_dist_var = tk.DoubleVar(value=5.00)
        spin_row(6, "활동 인정 이동거리(px)", self.move_dist_var, from_=0.5, to=100.0, increment=0.5, format="%.2f")

        self.expected_count_var = tk.IntVar(value=0)
        spin_row(7, "예상 투입 개체 수(선택)", self.expected_count_var, from_=0, to=1000, increment=1)

        self.show_mask_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="검출 마스크 표시", variable=self.show_mask_var).grid(
            row=8, column=0, columnspan=2, padx=10, pady=3, sticky="w"
        )
        self.auto_separate_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="접촉 개체 자동 분리", variable=self.auto_separate_var).grid(
            row=9, column=0, columnspan=2, padx=10, pady=3, sticky="w"
        )

        self._section_row(f, 10, "분리 민감도")
        self.separation_sensitivity_var = tk.StringVar(value="낮음")
        ttk.Combobox(f, textvariable=self.separation_sensitivity_var, values=["낮음", "중간", "높음"],
                     state="readonly", width=8).grid(row=10, column=1, padx=(0, 10), pady=5, sticky="e")

        ttk.Button(f, text="작은 점 잡음 억제 권장값", command=self._apply_noise_preset).grid(
            row=11, column=0, columnspan=2, padx=10, pady=(6, 3), sticky="ew"
        )
        ttk.Button(f, text="설정 적용", command=self._apply_settings).grid(
            row=12, column=0, columnspan=2, padx=10, pady=3, sticky="ew"
        )
        self.analyze_btn = ttk.Button(f, text="▶ 분석 시작", command=self._toggle_analysis, style="Accent.TButton")
        self.analyze_btn.grid(row=13, column=0, columnspan=2, padx=10, pady=(3, 4), sticky="ew")

    # ---- 실시간 판독 ----
    def _build_stats_section(self, parent):
        f = self._card(parent, None, "실시간 판독")
        for col, (key, label, color) in enumerate([
            ("activity", "활동", GREEN), ("observing", "관찰", YELLOW), ("death_suspect", "사멸 의심", RED),
        ]):
            cell = tk.Frame(f, bg=BG)
            cell.grid(row=0, column=col, padx=8, pady=(2, 4), sticky="n")
            tk.Label(cell, text=label, bg=BG, fg=MUTED_FG, font=(FONT_FAMILY, 9)).pack()
            self.count_value_labels = getattr(self, "count_value_labels", {})
            lbl = tk.Label(cell, text="0", bg=BG, fg=color, font=(FONT_MONO, 22, "bold"))
            lbl.pack()
            self.count_value_labels[key] = lbl
        f.grid_columnconfigure((0, 1, 2), weight=1)

        self.total_count_label = ttk.Label(f, text="현재 검출 수: 0", style="Muted.TLabel")
        self.total_count_label.grid(row=1, column=0, columnspan=3, pady=(6, 0))

    # ---- 4. 실험 기록 ----
    def _build_record_section(self, parent):
        f = self._card(parent, "05", "실험 기록")

        self.save_video_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="판독 영상도 저장", variable=self.save_video_var).pack(anchor="w", pady=(0, 6))

        btn_row = ttk.Frame(f)
        btn_row.pack(fill="x", pady=(0, 6))
        ttk.Button(btn_row, text="폴더", command=self._browse_record_dir, style="Compact.TButton").pack(
            side="left", expand=True, fill="x", padx=(0, 4)
        )
        self.record_btn = ttk.Button(btn_row, text="● 기록", command=self._toggle_record,
                                      style="CompactAccent.TButton")
        self.record_btn.pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(btn_row, text="캡처", command=self._save_screenshot, style="Compact.TButton").pack(
            side="left", expand=True, fill="x", padx=(4, 0)
        )

        self.record_dir_var = tk.StringVar(value="")
        self.record_dir_label = ttk.Label(f, text="저장 폴더: (미설정 - 분석 중 기록 시작 시 자동 생성)",
                                           style="Muted.TLabel", wraplength=360, justify="left")
        self.record_dir_label.pack(anchor="w")

    # ---- 실행 로그 (카메라 화면 아래) ----
    def _build_log_section(self, parent):
        f = self._card(parent, None, "실행 로그")
        f.pack_configure(fill="both", expand=True)
        f.master.pack_configure(fill="both", expand=True)  # 카드(outer)도 남는 세로 공간을 채우도록
        self.log_text = tk.Text(f, height=10, state="disabled", wrap="word", bg=FIELD_BG, fg=FG,
                                 insertbackground=FG, relief="flat", font=(FONT_FAMILY, 9),
                                 highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER)
        self.log_text.pack(fill="both", expand=True)

    # ---------- 카메라 연결/해제 ----------
    def _toggle_camera(self):
        if self.cam_thread is not None and self.cam_thread.is_alive():
            self._disconnect_camera()
        else:
            self._connect_camera()

    def _connect_camera(self):
        idx = int(self.cam_index_var.get())
        self.cam_stop_event.clear()
        self.cam_connect_btn.config(state="disabled")
        self._log(f"카메라 {idx} 연결 시도...")
        self.cam_thread = threading.Thread(target=self._capture_worker, args=(idx,), daemon=True)
        self.cam_thread.start()

    def _disconnect_camera(self):
        self.cam_stop_event.set()
        if self.analyzing:
            self._stop_analysis()
        self.cam_connect_btn.config(state="disabled")

    def _on_camera_connected(self):
        self.cam_connect_btn.config(text="연결 해제", state="normal")
        self.cam_status_label.config(text="카메라 연결됨", foreground=GREEN)

    def _on_camera_connect_failed(self):
        self.cam_connect_btn.config(text="연결", state="normal")
        self.cam_status_label.config(text="카메라 미연결", foreground=MUTED_FG)
        messagebox.showerror("연결 실패", "카메라를 열 수 없습니다. 번호를 확인하세요.")

    def _on_camera_disconnected(self):
        self.cam_thread = None
        self.cam_connect_btn.config(text="연결", state="normal")
        self.cam_status_label.config(text="카메라 미연결", foreground=MUTED_FG)

    # ---------- 캡처/판독 백그라운드 스레드 ----------
    def _capture_worker(self, camera_index):
        try:
            cam = Camera(camera_index, CAP_W, CAP_H)
        except Exception as e:
            self._log_threadsafe(f"카메라 열기 실패: {e}")
            self.root.after(0, self._on_camera_connect_failed)
            return

        self.cam = cam
        self._log_threadsafe(f"카메라 {camera_index} 연결됨")
        self.root.after(0, self._on_camera_connected)

        try:
            while not self.cam_stop_event.is_set():
                ok, frame = cam.read()
                if not ok:
                    self._log_threadsafe("프레임을 읽지 못했습니다. 카메라 연결을 확인하세요.")
                    break

                zoom = self.zoom_var.get()
                if zoom > 1.0:
                    frame = enhance.digital_zoom(frame, zoom, center=(int(self.pan_center[0]), int(self.pan_center[1])))
                if self.clahe_var.get() or self.sharpen_var.get():
                    frame = enhance.apply(frame, zoom=1.0, do_sharpen=self.sharpen_var.get(),
                                           do_clahe=self.clahe_var.get())
                self.last_raw_frame = frame

                if self.baseline_request["active"]:
                    self.baseline_request["frames"].append(frame.copy())
                    if len(self.baseline_request["frames"]) >= self.baseline_request["target"]:
                        self.baseline.capture(self.baseline_request["frames"])
                        self.baseline_request = {"active": False, "frames": [], "target": 30}
                        self._log_threadsafe("빈 여과지 기준영상 촬영 완료")
                        self.root.after(0, self._refresh_ready_caption)

                if self.analyzing and self.processor is not None:
                    display, counts, _tracked = self.processor.process(frame)
                    self._push_counts(counts)
                    if self.record_active:
                        if self.record_writer is not None:
                            self.record_writer.write(display)
                        self._record_frame_i += 1
                        if self.record_csv is not None and self._record_frame_i % 20 == 0:
                            total = sum(counts.values())
                            self.record_csv.write(
                                f"{datetime.now().isoformat()},{counts['activity']},{counts['observing']},"
                                f"{counts['death_suspect']},{total}\n"
                            )
                            self.record_csv.flush()
                else:
                    display = frame.copy()
                    if self.petri_circle is not None:
                        cx, cy, r = self.petri_circle
                        cv2.circle(display, (cx, cy), r, (0, 200, 0), 2)

                self.last_display_frame = display
                self._push_preview(display)
        finally:
            cam.release()
            self.cam = None
            self._log_threadsafe("카메라 연결 해제됨")
            self.root.after(0, self._on_camera_disconnected)

    # ---------- 미리보기/캔버스 드래그 ----------
    def _push_preview(self, display_bgr):
        preview = cv2.resize(display_bgr, (PREVIEW_W, PREVIEW_H))
        img = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
        try:
            self.frame_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.frame_queue.put_nowait(img)
        except queue.Full:
            pass

    def _push_counts(self, counts):
        try:
            self.counts_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.counts_queue.put_nowait(counts)
        except queue.Full:
            pass

    def _poll_preview(self):
        try:
            img = self.frame_queue.get_nowait()
            self.current_photo = ImageTk.PhotoImage(img)
            self.canvas.itemconfig(self.canvas_image_id, image=self.current_photo)
        except queue.Empty:
            pass
        try:
            counts = self.counts_queue.get_nowait()
            self._update_count_labels(counts)
        except queue.Empty:
            pass
        self.root.after(40, self._poll_preview)

    def _update_count_labels(self, counts):
        total = sum(counts.values())
        self.count_value_labels["activity"].config(text=str(counts["activity"]))
        self.count_value_labels["observing"].config(text=str(counts["observing"]))
        self.count_value_labels["death_suspect"].config(text=str(counts["death_suspect"]))
        self.total_count_label.config(text=f"현재 검출 수: {total}")

    def _on_canvas_press(self, event):
        self._drag_start = (event.x, event.y)
        if self.interaction_mode == "petri_manual":
            if self._petri_preview_id is not None:
                self.canvas.delete(self._petri_preview_id)
            self._petri_preview_id = self.canvas.create_oval(
                event.x, event.y, event.x, event.y, outline=GREEN, width=2
            )

    def _on_canvas_drag(self, event):
        if self._drag_start is None:
            return
        x1, y1 = self._drag_start
        if self.interaction_mode == "petri_manual":
            r = ((event.x - x1) ** 2 + (event.y - y1) ** 2) ** 0.5
            if self._petri_preview_id is not None:
                self.canvas.coords(self._petri_preview_id, x1 - r, y1 - r, x1 + r, y1 + r)
            return

        zoom = self.zoom_var.get()
        if zoom <= 1.0:
            return
        dx, dy = event.x - x1, event.y - y1
        self._drag_start = (event.x, event.y)
        scale = PREVIEW_W / CAP_W
        raw_dx = (dx / scale) / zoom
        raw_dy = (dy / scale) / zoom
        self.pan_center[0] = max(0, min(CAP_W, self.pan_center[0] - raw_dx))
        self.pan_center[1] = max(0, min(CAP_H, self.pan_center[1] - raw_dy))

    def _on_canvas_release(self, event):
        if self.interaction_mode == "petri_manual" and self._drag_start is not None:
            x1, y1 = self._drag_start
            scale = PREVIEW_W / CAP_W
            circle = petri.circle_from_drag(x1 / scale, y1 / scale, event.x / scale, event.y / scale)
            self._set_petri_circle(circle)
            self._log(f"페트리디쉬 수동 지정: 중심({circle[0]},{circle[1]}) 반지름 {circle[2]}px")
            if self._petri_preview_id is not None:
                self.canvas.delete(self._petri_preview_id)
                self._petri_preview_id = None
            self.interaction_mode = "pan"
            self.manual_petri_btn.config(text="수동 지정")
        self._drag_start = None

    def _center_view(self):
        self.pan_center = [CAP_W / 2, CAP_H / 2]
        self._log("보기를 화면 중앙으로 재설정했습니다.")

    # ---------- 페트리디쉬 ----------
    def _auto_detect_petri(self):
        if self.last_raw_frame is None:
            messagebox.showinfo("안내", "먼저 카메라를 연결하세요.")
            return
        circle = petri.detect_circle(self.last_raw_frame)
        if circle is None:
            messagebox.showwarning("검출 실패", "원형 접시를 찾지 못했습니다. 수동 지정을 사용하세요.")
            return
        self._set_petri_circle(circle)
        self._log(f"페트리디쉬 자동 검출: 중심({circle[0]},{circle[1]}) 반지름 {circle[2]}px")

    def _toggle_manual_petri(self):
        if self.interaction_mode == "petri_manual":
            self.interaction_mode = "pan"
            self.manual_petri_btn.config(text="수동 지정")
        else:
            self.interaction_mode = "petri_manual"
            self.manual_petri_btn.config(text="드래그하세요")

    def _set_petri_circle(self, circle):
        self.petri_circle = circle
        if self.processor is not None:
            self.processor.set_petri_circle(circle)
        self._refresh_ready_caption()

    def _refresh_ready_caption(self):
        if self.analyzing:
            return  # 분석 중에는 _start_analysis가 띄운 "분석 중" 캡션을 그대로 둔다
        mode = MODE_KEYS[self.detect_mode_var.get()]
        missing = []
        if self.petri_circle is None:
            missing.append("페트리디쉬 영역")
        if mode in ("diff", "hybrid") and not self.baseline.ready:
            missing.append("빈 기준영상")
        if missing:
            self.caption_label.config(text=f"{', '.join(missing)}을(를) 설정하세요.", foreground=YELLOW)
        else:
            self.caption_label.config(text="설정 완료 — '분석 시작'을 누르세요.", foreground=GREEN)

    # ---------- 기준영상 ----------
    def _start_baseline_capture(self):
        if self.cam is None:
            messagebox.showinfo("안내", "먼저 카메라를 연결하세요.")
            return
        if self.baseline_request["active"]:
            return
        self.baseline_request = {"active": True, "frames": [], "target": 30}
        self._log("빈 여과지 기준영상 30프레임 촬영 시작...")

    # ---------- 판독 설정 ----------
    def _read_settings(self):
        try:
            weights = self.weights_var.get().strip()
            weights_path = os.path.join(BASE_DIR, weights) if not os.path.isabs(weights) else weights
            return dict(
                mode=MODE_KEYS[self.detect_mode_var.get()],
                weights_path=weights_path,
                yolo_conf=float(self.yolo_conf_var.get()),
                death_seconds=int(self.death_seconds_var.get()),
                min_area=int(self.min_area_var.get()),
                max_area=int(self.max_area_var.get()),
                diff_thresh=int(self.diff_thresh_var.get()),
                denoise_strength=int(self.denoise_var.get()),
                link_distance=float(self.link_dist_var.get()),
                move_distance=float(self.move_dist_var.get()),
                expected_count=int(self.expected_count_var.get()),
                show_mask=bool(self.show_mask_var.get()),
                auto_separate=bool(self.auto_separate_var.get()),
                separation_sensitivity=self.separation_sensitivity_var.get(),
            )
        except (tk.TclError, ValueError):
            messagebox.showerror("입력 오류", "판독 설정 값을 확인하세요.")
            return None

    def _apply_settings(self):
        s = self._read_settings()
        if s is None:
            return
        if self.processor is not None:
            self.processor.update_settings(**s)
            self._log("설정을 적용했습니다.")
        else:
            self._log("설정을 저장했습니다 (분석 시작 시 적용됩니다).")

    def _apply_noise_preset(self):
        self.diff_thresh_var.set(50)
        self.denoise_var.set("7")
        self.min_area_var.set(90)
        self._log("작은 점 잡음 억제 권장값을 적용했습니다. '설정 적용'을 눌러 반영하세요.")

    # ---------- 분석 시작/중지 ----------
    def _toggle_analysis(self):
        if self.analyzing:
            self._stop_analysis()
        else:
            self._start_analysis()

    def _start_analysis(self):
        if self.cam is None:
            messagebox.showwarning("안내", "먼저 카메라를 연결하세요.")
            return
        s = self._read_settings()
        if s is None:
            return
        if s["mode"] in ("diff", "hybrid") and not self.baseline.ready:
            messagebox.showwarning("안내", "빈 여과지 기준영상을 먼저 촬영하세요.")
            return
        if self.petri_circle is None:
            if not messagebox.askyesno("안내", "페트리디쉬 영역이 설정되지 않았습니다. 화면 전체를 대상으로 분석할까요?"):
                return

        self.processor = ExperimentProcessor(self.baseline, self.petri_circle, **s)
        if s["mode"] in ("yolo", "hybrid") and self.processor.yolo_missing:
            if s["mode"] == "yolo":
                messagebox.showerror("가중치 없음",
                                      f"YOLO 가중치를 찾을 수 없습니다: {s['weights_path']}\n"
                                      "'찾아보기'로 학습된 .pt 파일을 선택하거나 탐지 방식을 바꾸세요.")
                self.processor = None
                return
            messagebox.showwarning("가중치 없음",
                                    f"YOLO 가중치를 찾을 수 없어 기준영상 차분만으로 동작합니다: {s['weights_path']}")

        self.analyzing = True
        self.analyze_btn.config(text="■ 분석 중지")
        self.caption_label.config(text=f"분석 중 ({self.detect_mode_var.get()})", foreground=GREEN)
        self._log(f"분석을 시작했습니다. (탐지 방식: {self.detect_mode_var.get()})")

    def _stop_analysis(self):
        self.analyzing = False
        self.analyze_btn.config(text="▶ 분석 시작")
        if self.record_active:
            self._stop_record()
        self._log("분석을 중지했습니다.")
        self._refresh_ready_caption()

    # ---------- 실험 기록 ----------
    def _browse_record_dir(self):
        path = filedialog.askdirectory(title="저장 폴더 선택")
        if path:
            self.record_dir_var.set(path)
            self.record_dir_label.config(text=f"저장 폴더: {path}")

    def _toggle_record(self):
        if self.record_active:
            self._stop_record()
        else:
            self._start_record()

    def _start_record(self):
        if not self.analyzing:
            messagebox.showwarning("안내", "먼저 분석을 시작하세요.")
            return
        dir_ = self.record_dir_var.get().strip()
        if not dir_:
            dir_ = os.path.join(BASE_DIR, "logs", "experiments", datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.record_dir_var.set(dir_)
            self.record_dir_label.config(text=f"저장 폴더: {dir_}")
        os.makedirs(dir_, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.record_csv = open(os.path.join(dir_, f"reading_log_{ts}.csv"), "w", encoding="utf-8")
        self.record_csv.write("timestamp,activity,observing,death_suspect,total\n")

        if self.save_video_var.get():
            path = os.path.join(dir_, f"reading_{ts}.mp4")
            self.record_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (CAP_W, CAP_H))
            self._log(f"판독 영상 저장: {path}")

        self._record_frame_i = 0
        self.record_active = True
        self.record_btn.config(text="■ 중지")
        self._log(f"실험 기록 시작: {dir_}")

    def _stop_record(self):
        self.record_active = False
        if self.record_writer is not None:
            self.record_writer.release()
            self.record_writer = None
        if self.record_csv is not None:
            self.record_csv.close()
            self.record_csv = None
        self.record_btn.config(text="● 기록")
        self._log("실험 기록을 중지했습니다.")

    def _save_screenshot(self):
        if self.last_display_frame is None:
            messagebox.showinfo("안내", "표시할 화면이 없습니다.")
            return
        dir_ = self.record_dir_var.get().strip() or os.path.join(BASE_DIR, "logs")
        os.makedirs(dir_, exist_ok=True)
        path = os.path.join(dir_, f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.jpg")
        cv2.imwrite(path, self.last_display_frame)
        self._log(f"화면 저장: {path}")

    # ---------- 로그/종료 ----------
    def _log_threadsafe(self, msg: str):
        self.root.after(0, lambda m=msg: self._log(m))

    def _log(self, msg: str):
        self.log_text.config(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def on_close(self):
        busy = (self.cam_thread is not None and self.cam_thread.is_alive()) or self.analyzing or self.record_active
        if busy and not messagebox.askyesno("종료 확인", "실행 중인 작업이 있습니다. 종료할까요?"):
            return
        if self.record_active:
            self._stop_record()
        self.cam_stop_event.set()
        if self.cam_thread is not None:
            self.cam_thread.join(timeout=3)
        self.root.destroy()


if __name__ == "__main__":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # 고해상도(DPI 스케일링) 화면에서 흐릿해지는 것 방지
    except Exception:
        pass
    root = tk.Tk()
    TermiteApp(root)
    root.mainloop()
