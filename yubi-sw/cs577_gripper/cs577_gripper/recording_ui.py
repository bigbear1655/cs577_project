"""Desktop controls for collecting and reviewing ROS bag episodes."""

from io import BytesIO
import json
from pathlib import Path
import signal
import subprocess
from time import monotonic
import tkinter as tk
from tkinter import font, messagebox, ttk

from PIL import Image, ImageTk
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from std_srvs.srv import Trigger

from . import CAMERA_IMAGE_TOPIC, INPUT_TIMEOUT


BACKGROUND = "#edf1f5"
PANEL = "#ffffff"
TEXT = "#182638"
MUTED = "#52647a"
ACCENT = "#175bba"
ERROR = "#9d3434"
SUCCESS = "#176449"
PREVIEW_BACKGROUND = "#14202d"
INPUTS = {"pico": "PICO Tracker", "camera": "카메라 영상", "motor": "Teensy 엔코더"}
INPUT_STATES = {
    "ok": ("유효", SUCCESS),
    "untracked": ("무효 · 추적 끊김", ERROR),
    "stale": ("무효 · 수신 끊김", ERROR),
    "waiting": ("첫 수신 대기", MUTED),
    "disabled": ("미설정", MUTED),
    "offline": ("녹화기 연결 대기", MUTED),
}
INVALID_INPUT = {"pico": "무효 · 자세 미수신", "camera": "무효 · 동기 프레임 없음"}
SHORTCUT_ACTIONS = {"space": "start_review", "s": "save", "d": "discard"}
RECORDING_BUTTONS = {
    "start_review": ("녹화 시작 (Space)", "시작 중…", "Primary.TButton"),
    "stop": ("정지 (Space)", "정지 중…", "Stop.TButton"),
    "save": ("저장 (S)", "저장 중…", "Save.TButton"),
    "discard": ("폐기 (D)", "폐기 중…", "Discard.TButton"),
}
BUTTON_COLORS = {
    "TButton": ("#285f90", "#214f79", "#173b5c"),
    "Primary.TButton": (ACCENT, "#104b9b", "#0d3977"),
    "Stop.TButton": ("#a84418", "#8f3714", "#702a0d"),
    "Save.TButton": (SUCCESS, "#11553d", "#0d412e"),
    "Discard.TButton": (ERROR, "#852828", "#661d1d"),
}


class RecordingWindow:
    def __init__(self, root, node):
        self.root = root
        self.node = node
        camera_source = node.declare_parameter("camera_source", "gopro").value
        self.camera_name = {"gopro": "GoPro", "d405": "D405"}.get(camera_source, "카메라")
        self.clients = {
            action: node.create_client(Trigger, f"/cs577/episode/{action}")
            for action in ("status", "start_review", "stop", "save", "discard", "register_start_tag")
        }
        self.clients["set_experiment"] = node.create_client(SetParameters, "/cs577/episode/set_parameters")
        self.snapshot = None
        self.reported_experiment = None
        self.request = None
        self.next_poll = 0.0
        self.folder_process = None
        self.shortcut_jobs = {}
        self.shutdown_requested = False
        self.preview_frame = None
        self.preview_received = 0.0
        self.preview_drawn = None
        self.preview_size = None
        self.preview_photo = None
        # A slow preview can skip frames without holding up the recorder's reliable subscription.
        preview_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(CompressedImage, f"/cs577/{CAMERA_IMAGE_TOPIC}", self.receive_preview, preview_qos)
        self.goal = tk.StringVar(value="10")
        self.experiment = tk.StringVar()
        self.count_text = tk.StringVar()
        self.progress_text = tk.StringVar()
        self.state_text = tk.StringVar()
        self.detail_text = tk.StringVar()
        self.notice = tk.StringVar()
        self.path_text = tk.StringVar()
        self.build()
        self.goal.trace_add("write", lambda *_: self.render())
        self.experiment.trace_add("write", lambda *_: self.render())
        self.render()
        self.poll_callback = root.after(0, self.poll)
        root.bind("<Destroy>", self.on_destroy, add="+")

    def build(self):
        root = self.root
        root.title("CS577 에피소드 녹화")
        root.configure(background=BACKGROUND)
        root.minsize(970, 655)
        root.geometry(f"{min(1170, max(970, root.winfo_screenwidth() - 48))}x690")
        family = next((name for name in ("Noto Sans CJK KR", "NanumGothic")
                       if name in font.families(root)), font.nametofont("TkDefaultFont").actual("family"))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", font=(family, 11), padding=(14, 8))
        for name, (normal, hover, pressed) in BUTTON_COLORS.items():
            colors = [("disabled", "#e3e9f0"), ("pressed", pressed), ("active", hover)]
            style.configure(name, background=normal, bordercolor=normal,
                            lightcolor=normal, darkcolor=normal, foreground="white", focuscolor="#b9dcff")
            style.map(name, background=colors, bordercolor=colors, lightcolor=colors, darkcolor=colors,
                      foreground=[("disabled", MUTED)])
        style.configure("Compact.TButton", padding=(12, 4))
        style.configure("Horizontal.TProgressbar", troughcolor="#e5ecf5", background=ACCENT,
                        bordercolor="#e5ecf5", lightcolor=ACCENT, darkcolor=ACCENT, thickness=9)

        page = tk.Frame(root, bg=BACKGROUND, padx=24, pady=20)
        page.pack(fill="both", expand=True)

        def label(parent, *, size=11, bold=False, color=TEXT, anchor="w", **kwargs):
            return tk.Label(parent, bg=parent["bg"], fg=color, anchor=anchor, justify="left",
                            font=(family, size, "bold" if bold else "normal"), **kwargs)

        label(page, text="CS577 에피소드 녹화", size=23, bold=True).pack(fill="x", pady=(0, 15))
        body = tk.Frame(page, bg=BACKGROUND)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=4, minsize=300)
        body.grid_rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=BACKGROUND)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))

        progress_card = tk.Frame(left, bg=PANEL, padx=17, pady=13)
        progress_card.pack(fill="x", pady=(0, 10))
        experiment_row = tk.Frame(progress_card, bg=PANEL)
        experiment_row.pack(fill="x", pady=(0, 10))
        label(experiment_row, text="실험 폴더", bold=True).pack(side="left", padx=(0, 10))
        self.experiment_button = ttk.Button(experiment_row, text="적용", style="Compact.TButton",
                                            command=lambda: self.run_action("set_experiment"))
        self.experiment_button.pack(side="right", padx=(8, 0))
        self.experiment_entry = ttk.Entry(experiment_row, textvariable=self.experiment, font=(family, 11), width=22)
        self.experiment_entry.pack(side="left", fill="x", expand=True)
        self.experiment_entry.bind("<Return>", self.apply_experiment)
        progress_row = tk.Frame(progress_card, bg=PANEL)
        progress_row.pack(fill="x")
        label(progress_row, textvariable=self.count_text, size=20, bold=True).pack(side="left")
        goal_entry = ttk.Entry(progress_row, width=7, textvariable=self.goal, font=(family, 12), justify="right")
        goal_entry.pack(side="right", padx=(8, 0))
        label(progress_row, text="목표 에피소드", color=MUTED).pack(side="right")
        self.progress = ttk.Progressbar(progress_card, mode="determinate")
        self.progress.pack(fill="x", pady=(8, 4))
        label(progress_card, textvariable=self.progress_text, size=10, color=MUTED).pack(fill="x")

        input_card = tk.Frame(left, bg=PANEL, padx=17, pady=13)
        input_card.pack(fill="x", pady=(0, 10))
        input_card.grid_columnconfigure(0, weight=1)
        label(input_card, text="센서 상태", size=14, bold=True).grid(row=0, column=0, sticky="w", pady=(0, 5))
        label(input_card, text="수신 Hz", size=10, color=MUTED).grid(row=0, column=1, pady=(0, 5))
        label(input_card, text="상태", size=10, color=MUTED).grid(row=0, column=2, sticky="w", padx=(12, 0), pady=(0, 5))
        self.input_rows = {}
        for row, (source, name) in enumerate(INPUTS.items(), 1):
            if source == "camera":
                name = f"{self.camera_name} 영상"
            label(input_card, text=name).grid(row=row, column=0, sticky="w", pady=3)
            rate = label(input_card, width=9, anchor="e")
            state = label(input_card, width=19, size=10)
            rate.grid(row=row, column=1, sticky="e", pady=3)
            state.grid(row=row, column=2, sticky="w", padx=(12, 0), pady=3)
            self.input_rows[source] = rate, state

        recording_card = tk.Frame(left, bg=PANEL, padx=17, pady=13)
        recording_card.pack(fill="x", pady=(0, 10))
        label(recording_card, textvariable=self.state_text, size=16, bold=True).pack(fill="x")
        label(recording_card, textvariable=self.detail_text, color=MUTED, wraplength=470).pack(fill="x", pady=(2, 10))
        controls = tk.Frame(recording_card, bg=PANEL)
        controls.pack(fill="x")
        self.buttons = {}
        for action, (title, _, button_style) in RECORDING_BUTTONS.items():
            button = ttk.Button(controls, text=title, style=button_style,
                                command=lambda name=action: self.run_action(name))
            button.pack(side="left", fill="x", expand=True, padx=(0, 6) if action != "discard" else 0)
            self.buttons[action] = button

        footer = tk.Frame(left, bg=BACKGROUND)
        footer.pack(fill="x", side="bottom")
        self.folder_button = ttk.Button(footer, text="저장 폴더 열기", command=self.open_folder)
        self.folder_button.pack(side="right", padx=(8, 0))
        label(footer, textvariable=self.path_text, color=MUTED, size=9, wraplength=300).pack(side="left", fill="x")
        label(left, textvariable=self.notice, color=MUTED, wraplength=470).pack(fill="x", pady=(0, 7))

        preview_card = tk.Frame(body, bg=PANEL, padx=17, pady=13)
        preview_card.grid(row=0, column=1, sticky="nsew")
        label(preview_card, text=f"{self.camera_name} 미리보기", size=14, bold=True).pack(fill="x", pady=(0, 10))
        self.tag_controls = tk.Frame(preview_card, bg=PANEL)
        self.tag_button = ttk.Button(self.tag_controls, text="기준 위치 등록", style="Compact.TButton",
                                     command=lambda: self.run_action("register_start_tag"))
        self.tag_button.pack(side="right", padx=(8, 0))
        tag_info = tk.Frame(self.tag_controls, bg=PANEL)
        tag_info.pack(side="left", fill="x", expand=True)
        self.tag_status = label(tag_info, size=10, bold=True, wraplength=240)
        self.tag_status.pack(fill="x")
        self.tag_reference = label(tag_info, size=10, bold=True, wraplength=240)
        self.tag_reference.pack(fill="x", pady=(3, 0))
        for tag_label in (self.tag_status, self.tag_reference):
            tag_label.bind("<Configure>", lambda event: event.widget.configure(wraplength=max(60, event.width - 4)))
        self.preview = tk.Canvas(preview_card, bg=PREVIEW_BACKGROUND, highlightthickness=0, width=1, height=1)
        self.preview.pack(fill="both", expand=True)
        self.preview_image_item = self.preview.create_image(0, 0)
        self.tag_outline = self.preview.create_polygon(
            0, 0, 0, 0, 0, 0, 0, 0, fill="", width=2, dash=(5, 3), state="hidden")
        self.preview_text_item = self.preview.create_text(0, 0, text=f"{self.camera_name} 영상 대기 중", fill="#d8e3ed",
                                                          font=(family, 12), justify="center")
        self.preview.bind("<Configure>", self.center_preview)

        # Handle Space before Tk's focused-button binding and from elsewhere in the window.
        for widget in (root, *self.buttons.values(), self.folder_button):
            widget.bind("<KeyPress>", self.handle_shortcut)
            widget.bind("<KeyRelease>", self.handle_shortcut)

    def handle_shortcut(self, event):
        key = event.keysym.lower()
        if key not in SHORTCUT_ACTIONS or isinstance(event.widget, ttk.Entry):
            return
        if key == "space" and event.widget in (self.experiment_button, self.tag_button):
            return
        pending = self.shortcut_jobs.pop(key, None)
        if pending is not None:
            self.root.after_cancel(pending)
        if event.type == tk.EventType.KeyRelease:
            # X11 auto-repeat can queue a release immediately followed by another press.
            self.shortcut_jobs[key] = self.root.after_idle(self.invoke_shortcut, key)
        return "break"

    def invoke_shortcut(self, key):
        self.shortcut_jobs.pop(key)
        action = SHORTCUT_ACTIONS[key]
        if key == "space" and self.buttons["stop"].instate(("!disabled",)):
            action = "stop"
        self.buttons[action].invoke()

    def goal_count(self):
        try:
            return max(0, int(self.goal.get()))
        except ValueError:
            return 0

    def apply_experiment(self, event):
        self.experiment_button.invoke()
        return "break"

    def render(self):
        snapshot = self.snapshot
        statuses = snapshot.get("inputs", {}) if snapshot else {}
        tag = snapshot.get("start_tag") if snapshot else None
        tag_blocked = tag is not None and not tag["ready"]
        for source, (rate, state) in self.input_rows.items():
            current = statuses.get(source, {})
            condition = current.get("state", "offline")
            hz = current.get("hz")
            if condition == "invalid":
                description, color = INVALID_INPUT.get(source, "무효"), ERROR
            else:
                description, color = INPUT_STATES.get(condition, INPUT_STATES["offline"])
            rate.configure(text=f"{hz:.1f}" if hz is not None and condition not in ("waiting", "disabled") else "–")
            state.configure(text=description, fg=color)
        goal = self.goal_count()
        saved = snapshot["saved"] if snapshot else None
        state = snapshot["state"] if snapshot else "offline"
        pending = self.request[0] if self.request is not None else None
        busy = pending is not None and pending != "status"
        current_experiment = snapshot.get("experiment_name", "") if snapshot else ""
        draft_experiment = self.experiment.get()
        editing_experiment = draft_experiment != current_experiment
        can_edit = state == "idle" and not busy
        self.experiment_entry.configure(state="normal" if can_edit else "disabled")
        self.experiment_button.configure(
            state="normal" if can_edit and editing_experiment and draft_experiment.strip() else "disabled",
            text="적용 중…" if pending == "set_experiment" else "적용")
        if tag is None:
            self.tag_controls.pack_forget()
        else:
            if not self.tag_controls.winfo_manager():
                self.tag_controls.pack(fill="x", pady=(0, 8), before=self.preview)
            detected = tag["can_register"]
            message = tag["message"]
            if detected and (not current_experiment or editing_experiment):
                message = "태그 감지 · 실험 폴더 적용 후 등록"
            self.tag_status.configure(text=message, fg=SUCCESS if tag["ready"] else ACCENT if detected else MUTED)
            can_register = can_edit and current_experiment and not editing_experiment and tag["can_register"]
            reference = tag["reference"]
            title = "기준 위치 등록" if reference is None else "기준 위치 다시 등록"
            self.tag_button.configure(state="normal" if can_register else "disabled",
                                      text="등록 중…" if pending == "register_start_tag" else title)
            if reference is None:
                self.tag_reference.configure(text="기준 미등록", fg=MUTED, bg=PANEL)
            else:
                x = sum(point[0] for point in reference) / len(reference)
                y = sum(point[1] for point in reference) / len(reference)
                self.tag_reference.configure(text=f"등록됨 · 태그 중심 X {x:.0%}  Y {y:.0%}",
                                             fg=SUCCESS, bg="#e5f4ed")
        self.render_tag_outline()
        at_goal = saved is not None and 0 < goal <= saved
        self.count_text.set(f"저장 {saved if saved is not None else '–'} / {goal or '–'}개")
        self.progress.configure(value=(100 * min(saved, goal) / goal) if saved is not None and goal else 0)
        if goal == 0:
            progress = "목표를 1 이상의 정수로 입력하세요."
        elif saved is None:
            progress = "저장 개수를 확인하는 중입니다."
        elif at_goal:
            progress = "목표 달성 · 더 녹화하려면 목표를 높이세요."
        else:
            progress = f"목표까지 {goal - saved}개 남았습니다."
        self.progress_text.set(progress)

        allowed = set()
        if state == "recording":
            minutes, seconds = divmod(snapshot["elapsed_s"], 60)
            title = f"녹화 중  {minutes:02d}:{seconds:02d}"
            missing = snapshot["missing"]
            detail = snapshot["write_error"] or (
                "센서 입력 끊김 · " + ", ".join(missing) if missing
                else "정지를 누르면 저장 또는 폐기를 선택할 수 있습니다.")
            allowed.add("stop")
        elif state == "review":
            title = "저장 여부 선택"
            if snapshot["can_save"]:
                detail = "녹화가 완료됐습니다. 이 에피소드를 저장하거나 폐기하세요."
                allowed.update(("save", "discard"))
            else:
                detail = "기록이 불완전합니다. 폐기한 뒤 다시 녹화할 수 있습니다."
                allowed.add("discard")
        elif state == "direct_recording":
            title, detail = "다른 방식으로 녹화 중", "기존 녹화가 끝나면 이 화면에서 시작할 수 있습니다."
        elif state == "idle":
            missing = snapshot["missing"]
            if not current_experiment or editing_experiment:
                title, detail = "실험 폴더 지정", "실험 폴더 이름을 입력하고 적용하세요."
            elif missing:
                title, detail = "센서 입력 대기", "연결 확인 · " + ", ".join(missing)
            elif tag_blocked:
                title, detail = "시작 위치 대기", ""
            else:
                title, detail = "녹화 준비 완료", "녹화 시작을 누르면 새 에피소드가 시작됩니다."
                if goal and not at_goal:
                    allowed.add("start_review")
        else:
            title, detail = "녹화기 연결 대기", "수집기가 실행되면 자동으로 연결됩니다."
        self.state_text.set(title)
        self.detail_text.set("녹화기가 요청을 처리 중입니다." if busy else detail)
        for action, button in self.buttons.items():
            enabled = action in allowed and not busy
            title, waiting, _ = RECORDING_BUTTONS[action]
            button.configure(state="normal" if enabled else "disabled", text=waiting if pending == action else title)
        self.path_text.set(snapshot["output_dir"] if snapshot else "")
        self.folder_button.configure(
            state="normal" if self.output_folder() and self.folder_process is None else "disabled",
            text="폴더 여는 중…" if self.folder_process is not None else "저장 폴더 열기")

    def receive_preview(self, msg):
        self.preview_frame = msg
        self.preview_received = monotonic()

    def center_preview(self, event):
        for item in (self.preview_image_item, self.preview_text_item):
            self.preview.coords(item, event.width / 2, event.height / 2)
        self.preview.itemconfigure(self.preview_text_item, width=max(1, event.width - 24))

    def show_preview_note(self, text):
        self.preview.itemconfigure(self.preview_image_item, image="")
        self.preview.itemconfigure(self.preview_text_item, text=text)
        self.preview_photo = None
        self.render_tag_outline()

    def render_tag_outline(self):
        tag = self.snapshot.get("start_tag") if self.snapshot and self.snapshot["state"] == "idle" else None
        reference = tag["reference"] if tag else None
        if reference is None or self.preview_photo is None:
            self.preview.itemconfigure(self.tag_outline, state="hidden")
            return
        width, height = self.preview_photo.width(), self.preview_photo.height()
        left = (self.preview.winfo_width() - width) / 2
        top = (self.preview.winfo_height() - height) / 2
        corners = [value for x, y in reference for value in (left + x * width, top + y * height)]
        self.preview.coords(self.tag_outline, *corners)
        self.preview.itemconfigure(self.tag_outline, state="normal",
                                   outline="#54dcb0" if tag["ready"] else "#ffcd73")

    def render_preview(self, now):
        size = (self.preview.winfo_width(), self.preview.winfo_height())
        if min(size) <= 1:
            return
        frame = self.preview_frame
        if frame is None or now - self.preview_received > INPUT_TIMEOUT:
            inputs = self.snapshot.get("inputs", {}) if self.snapshot else {}
            if inputs.get("camera", {}).get("state") == "disabled":
                self.show_preview_note("카메라 미설정")
            else:
                state = "대기 중" if frame is None else "수신 끊김"
                self.show_preview_note(f"{self.camera_name} 영상 {state}")
            return
        if frame is self.preview_drawn and size == self.preview_size:
            return
        self.preview_drawn, self.preview_size = frame, size
        try:
            with Image.open(BytesIO(frame.data), formats=["JPEG"]) as image:
                image.draft("RGB", size)
                image.thumbnail(size, getattr(Image, "Resampling", Image).BILINEAR)
                self.preview_photo = ImageTk.PhotoImage(image.convert("RGB"), master=self.root)
        except (OSError, ValueError, Image.DecompressionBombError):
            self.show_preview_note(f"{self.camera_name} 영상 프레임을 읽을 수 없습니다.")
            return
        self.preview.itemconfigure(self.preview_image_item, image=self.preview_photo)
        self.preview.itemconfigure(self.preview_text_item, text="")
        self.render_tag_outline()

    def run_action(self, action):
        if action == "discard":
            folder = self.snapshot["folder"]
            if not messagebox.askyesno("에피소드 폐기", "이 에피소드를 폐기할까요?", parent=self.root):
                return
            if self.snapshot is None or self.snapshot["state"] != "review" or self.snapshot["folder"] != folder:
                return
        if self.request is not None:
            pending_action, future, _ = self.request
            if pending_action != "status":
                return
            self.clients[pending_action].remove_pending_request(future)
            self.request = None
        if not self.clients[action].service_is_ready():
            self.notice.set("녹화기 연결을 확인하세요.")
            self.snapshot = None
            self.render()
            return
        self.notice.set("")
        self.send(action, monotonic())
        self.render()

    def send(self, action, now):
        if action == "set_experiment":
            parameter = Parameter("experiment_name", value=self.experiment.get())
            request = SetParameters.Request(parameters=[parameter.to_parameter_msg()])
        else:
            request = Trigger.Request()
        future = self.clients[action].call_async(request)
        self.request = (action, future, now + (3 if action == "status" else 15))

    def poll(self):
        self.poll_callback = None
        try:
            if self.shutdown_requested or not rclpy.ok():
                self.root.destroy()
                return
            # Process both the preview subscription and the control service responses.
            for _ in range(2):
                rclpy.spin_once(self.node, timeout_sec=0)
        except ExternalShutdownException:
            self.root.destroy()
            return
        now = monotonic()
        if self.request is not None:
            action, future, deadline = self.request
            if future.done():
                self.request = None
                try:
                    self.handle_response(action, future.result())
                except (RuntimeError, TypeError, ValueError) as error:
                    self.snapshot = None
                    self.notice.set(f"녹화기 응답을 읽을 수 없습니다. {error}")
                self.render()
            elif now >= deadline:
                self.clients[action].remove_pending_request(future)
                self.request = None
                self.snapshot = None
                self.notice.set("응답 시간이 초과됐습니다. 녹화 상태를 다시 확인합니다.")
                self.render()
        if self.request is None and now >= self.next_poll:
            self.next_poll = now + 0.5
            if self.clients["status"].service_is_ready():
                self.send("status", now)
            elif self.snapshot is not None:
                self.snapshot = None
                self.render()
        if self.folder_process is not None:
            result = self.folder_process.poll()
            if result is not None:
                self.folder_process = None
                if result:
                    self.notice.set("파일 관리자에서 저장 폴더를 열 수 없습니다.")
                self.render()
        self.render_preview(now)
        self.poll_callback = self.root.after(25, self.poll)

    def handle_response(self, action, result):
        if action == "status":
            self.snapshot = json.loads(result.message) if result.success else None
            if self.snapshot is not None:
                name = self.snapshot.get("experiment_name", "")
                if self.reported_experiment is None or self.experiment.get() == self.reported_experiment:
                    if self.experiment.get() != name:
                        self.experiment.set(name)
                self.reported_experiment = name
            return
        if action == "set_experiment":
            response, = result.results
            if response.successful:
                self.snapshot = None
                self.next_poll = 0.0
                self.notice.set("실험 폴더를 적용했습니다.")
            else:
                self.notice.set(response.reason)
            return
        self.snapshot = None
        self.next_poll = 0.0
        if not result.success:
            self.notice.set(result.message)
        elif action == "save":
            self.notice.set(f"저장 완료 · {Path(result.message).name}")
        elif action == "discard":
            self.notice.set("에피소드를 폐기했습니다.")
        elif action == "register_start_tag":
            self.notice.set(result.message)

    def output_folder(self):
        if self.snapshot is not None:
            path = Path(self.snapshot["output_dir"])
            if path.is_dir():
                return path
        return None

    def open_folder(self):
        path = self.output_folder()
        if path is None or self.folder_process is not None:
            return
        try:
            self.folder_process = subprocess.Popen(["xdg-open", str(path)])
        except OSError:
            self.notice.set("파일 관리자에서 저장 폴더를 열 수 없습니다.")
        self.render()

    def close(self):
        if self.snapshot is not None and self.snapshot["state"] == "recording":
            if not messagebox.askokcancel("녹화 중", "창을 닫아도 녹화는 계속됩니다. 창을 다시 열어 정지할 수 있습니다.",
                                          parent=self.root):
                return
        self.root.destroy()

    def request_shutdown(self, *_):
        # Let the Tk poll close the window at its next tick, outside the signal handler.
        self.shutdown_requested = True

    def on_destroy(self, event):
        if event.widget is not self.root:
            return
        if self.poll_callback is not None:
            self.root.after_cancel(self.poll_callback)
            self.poll_callback = None
        for job in self.shortcut_jobs.values():
            self.root.after_cancel(job)
        self.shortcut_jobs.clear()


def main(args=None):
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise SystemExit(f"Could not open the recording window: {error}") from error
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("recording_ui", namespace="/cs577")
    window = RecordingWindow(root, node)
    root.protocol("WM_DELETE_WINDOW", window.close)
    previous_handlers = {sig: signal.signal(sig, window.request_shutdown) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
