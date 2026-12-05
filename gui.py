"""Ứng dụng giao diện desktop cho demo Helmet / No Helmet với YOLO11s.

Khởi động: python gui.py   hoặc nhấp đúp run_gui.bat trên Windows.
Tkinter/Pillow đảm nhiệm giao diện; OpenCV và YOLO xử lý trong thread nền
thông qua lớp điều phối src/gui_engine.py và lõi src/common.py.
"""
from __future__ import annotations

import ctypes
import os
import queue
import subprocess
import sys
from pathlib import Path
from threading import Event, Lock, Thread
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageDraw, ImageTk

from src.common import DEFAULT_CONF, DEFAULT_MODEL
from src.gui_engine import GuiConfig, process

BASE = Path(__file__).resolve().parent

# Bảng màu sáng tối giản, dịu mắt (Phong cách MedScan)
BG = "#F4F7F6"
SURFACE = "#FFFFFF"
SURFACE_ALT = "#F1F5F9"
SURFACE_HOVER = "#E2E8F0"
BORDER = "#DCE4EC"
TEXT = "#0F172A"
MUTED = "#64748B"

PRIMARY = "#146C53"
PRIMARY_HOVER = "#0F5642"
PRIMARY_SOFT = "#E6F4EF"
PRIMARY_SOFT_HOVER = "#D1ECE2"

RED = "#DC2626"
RED_HOVER = "#B91C1C"
RED_SOFT = "#FEE2E2"

BLUE = "#0284C7"
BLUE_SOFT = "#DBEAFE"
YELLOW = "#D97706"
DISABLED_BG = "#E2E8F0"
DISABLED_FG = "#94A3B8"
CANVAS_DARK = "#0F172A"

FONT = "Segoe UI"


def enable_windows_dpi():
    """Giúp chữ và các nút bo tròn hiển thị sắc nét trên Windows 10/11."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def resolve_path(raw: str) -> Path:
    path = Path(raw.strip().strip('"')).expanduser()
    return path if path.is_absolute() else BASE / path


def ui_label(parent, text, size=10, color=TEXT, bold=False, bg=None, **kwargs):
    return tk.Label(
        parent,
        text=text,
        font=(FONT, size, "bold" if bold else "normal"),
        fg=color,
        bg=bg or parent.cget("bg"),
        **kwargs,
    )


def make_step_header(parent, step_num: str, title: str, subtitle: str = ""):
    """Tạo tiêu đề đánh số (01, 02, AI) thoáng mắt giúp người mới dễ thao tác."""
    wrap = tk.Frame(parent, bg=SURFACE)
    wrap.pack(fill="x", pady=(0, 14))

    badge = tk.Label(
        wrap,
        text=step_num,
        bg=PRIMARY_SOFT,
        fg=PRIMARY,
        font=(FONT, 9, "bold"),
        width=3,
        pady=3,
    )
    badge.pack(side="left", anchor="n", padx=(0, 10), pady=(1, 0))

    text_box = tk.Frame(wrap, bg=SURFACE)
    text_box.pack(side="left", fill="x", expand=True)
    ui_label(text_box, title, 10, TEXT, True, SURFACE).pack(anchor="w")
    if subtitle:
        ui_label(text_box, subtitle, 8, MUTED, False, SURFACE).pack(anchor="w", pady=(2, 0))
    return wrap


class RoundedButton(tk.Canvas):
    """Nút bấm bo tròn mềm mại dùng Pillow khử răng cưa + chữ sắc nét của Tkinter."""

    def __init__(
        self,
        parent,
        text: str,
        command,
        *,
        bg=PRIMARY,
        hover_bg=PRIMARY_HOVER,
        fg="#FFFFFF",
        border_color=None,
        radius=13,
        height=42,
        width=None,
        font_size=10,
        bold=True,
        align="center",
        pad_x=16,
        state="normal",
    ):
        parent_bg = parent.cget("bg")
        super().__init__(
            parent,
            height=height,
            width=width if width else 10,
            bg=parent_bg,
            highlightthickness=0,
            bd=0,
            cursor="hand2" if state == "normal" else "arrow",
        )
        self._text = text
        self._command = command
        self._bg = bg
        self._hover_bg = hover_bg
        self._fg = fg
        self._border_color = border_color
        self._radius = radius
        self._font = (FONT, font_size, "bold" if bold else "normal")
        self._align = align
        self._pad_x = pad_x
        self._state = state
        self._hovered = False
        self._img_ref = None

        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonRelease-1>", self._on_click)

    def set_style(self, *, text=None, bg=None, hover_bg=None, fg=None, border_color=..., state=None):
        if text is not None:
            self._text = text
        if bg is not None:
            self._bg = bg
        if hover_bg is not None:
            self._hover_bg = hover_bg
        if fg is not None:
            self._fg = fg
        if border_color is not ...:
            self._border_color = border_color
        if state is not None:
            self._state = state
            self.configure(cursor="hand2" if state == "normal" else "arrow")
            if state != "normal":
                self._hovered = False
        self._redraw()

    def _on_enter(self, _event):
        if self._state == "normal":
            self._hovered = True
            self._redraw()

    def _on_leave(self, _event):
        if self._hovered:
            self._hovered = False
            self._redraw()

    def _on_click(self, event):
        if self._state != "normal" or not self._command:
            return
        w, h = self.winfo_width(), self.winfo_height()
        if 0 <= event.x <= w and 0 <= event.y <= h:
            self._command()

    def _redraw(self):
        w = max(self.winfo_width(), 20)
        h = max(self.winfo_height(), 20)

        if self._state != "normal":
            fill_color = DISABLED_BG
            text_color = DISABLED_FG
            outline = BORDER
        else:
            fill_color = self._hover_bg if self._hovered else self._bg
            text_color = self._fg
            outline = self._border_color

        scale = 3
        sw, sh = w * scale, h * scale
        sr = min(self._radius * scale, sh // 2, sw // 2)

        img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        inset = scale if outline else 0
        draw.rounded_rectangle(
            [inset, inset, sw - inset - 1, sh - inset - 1],
            radius=sr,
            fill=fill_color,
            outline=outline,
            width=scale if outline else 0,
        )
        img = img.resize((w, h), Image.Resampling.LANCZOS)
        self._img_ref = ImageTk.PhotoImage(img, master=self)

        self.delete("all")
        self.create_image(0, 0, image=self._img_ref, anchor="nw")

        if self._align == "left":
            self.create_text(self._pad_x, h / 2, text=self._text, fill=text_color, font=self._font, anchor="w")
        else:
            self.create_text(w / 2, h / 2, text=self._text, fill=text_color, font=self._font, anchor="center")


class HelmetApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Helmet AI | Nhận diện mũ bảo hiểm – YOLO11s")
        self.geometry("1240x760")
        self.minsize(1040, 680)
        self.configure(bg=BG)

        self.mode = "image"
        self.source_by_mode = {"image": "test_images", "video": "test_videos/demo.mp4"}
        self.is_running = False
        self.worker = None
        self.stop_event = Event()
        self.events = queue.Queue()
        self.frame_lock = Lock()
        self.latest_frame = None
        self.frame_data = None
        self.preview_pil = None
        self.photo = None
        self.closing = False

        # Tự ưu tiên models/best.pt mới nếu có, không thì dùng DEFAULT_MODEL trong src/common.py
        default_model = "models/best.pt" if (BASE / "models/best.pt").is_file() else DEFAULT_MODEL
        self.model_var = tk.StringVar(value=default_model)
        self.source_var = tk.StringVar(value="test_images")
        self.camera_var = tk.StringVar(value="0")
        self.conf_var = tk.DoubleVar(value=DEFAULT_CONF)
        self.record_var = tk.BooleanVar(value=True)

        self.input_title_var = tk.StringVar(value="Ảnh hoặc thư mục ảnh")
        self.model_info_var = tk.StringVar()
        self.frame_info_var = tk.StringVar(value="Chọn ảnh/video ở cột phải rồi bấm 'Bắt đầu nhận diện'")
        self.count_helmet_var = tk.StringVar(value="0")
        self.count_nohelmet_var = tk.StringVar(value="0")
        self.count_fps_var = tk.StringVar(value="—")
        self.count_processed_var = tk.StringVar(value="0")
        self.conf_label_var = tk.StringVar(value=f"{DEFAULT_CONF:.2f}")

        self._build()
        self._select_mode("image")
        self._update_model_status()
        self.model_var.trace_add("write", lambda *_: self._update_model_status())
        self.conf_var.trace_add("write", lambda *_: self.conf_label_var.set(f"{self.conf_var.get():.2f}"))
        self.after(50, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _create_card(self, parent, pad_x=16, pad_y=16):
        outer = tk.Frame(parent, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1)
        inner = tk.Frame(outer, bg=SURFACE)
        inner.pack(fill="both", expand=True, padx=pad_x, pady=pad_y)
        return outer, inner

    def _build(self):
        # 1. HEADER BAR thoáng rộng
        top = tk.Frame(self, bg=SURFACE, height=68, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill="x")
        top.pack_propagate(False)

        brand = tk.Frame(top, bg=SURFACE)
        brand.pack(side="left", padx=26, pady=12)
        tk.Label(
            brand, text="H", bg=PRIMARY, fg="#FFFFFF",
            font=(FONT, 14, "bold"), width=3
        ).pack(side="left", padx=(0, 12), ipady=3)

        title_stack = tk.Frame(brand, bg=SURFACE)
        title_stack.pack(side="left")
        ui_label(title_stack, "HELMET AI", 15, TEXT, True, SURFACE).pack(anchor="w")
        ui_label(title_stack, "Nhận diện mũ bảo hiểm tự động · YOLO11s", 8, MUTED, False, SURFACE).pack(anchor="w")

        self.header_status = ui_label(
            top, "●  Sẵn sàng sử dụng", 9, PRIMARY, True, PRIMARY_SOFT, padx=16, pady=6
        )
        self.header_status.pack(side="right", padx=26)

        # KHUNG CHÍNH 3 CỘT với khoảng cách rộng rãi
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=18)

        # 2. CỘT TRÁI — BƯỚC 1: CHỌN CHẾ ĐỘ (Các nút tách thưa rõ ràng)
        left_card, sidebar = self._create_card(body, pad_x=18, pad_y=20)
        left_card.configure(width=228)
        left_card.pack(side="left", fill="y")
        left_card.pack_propagate(False)

        make_step_header(sidebar, "01", "Chọn chế độ", "Bạn muốn kiểm tra gì?")

        self.mode_buttons = {}
        mode_defs = [
            ("image", "🖼   Nhận diện Ảnh"),
            ("video", "🎬   Nhận diện Video"),
            ("camera", "📷   Bật Webcam"),
        ]
        for key, label in mode_defs:
            btn = RoundedButton(
                sidebar,
                label,
                lambda m=key: self._select_mode(m),
                bg=SURFACE_ALT,
                hover_bg=PRIMARY_SOFT,
                fg=TEXT,
                border_color=BORDER,
                radius=14,
                height=44,
                font_size=10,
                align="left",
                pad_x=16,
            )
            btn.pack(fill="x", pady=8)
            self.mode_buttons[key] = btn

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill="x", pady=22)

        guide_box = tk.Frame(sidebar, bg=PRIMARY_SOFT, padx=14, pady=14)
        guide_box.pack(fill="x")
        ui_label(guide_box, "Cách dùng nhanh", 9, PRIMARY, True, PRIMARY_SOFT).pack(anchor="w", pady=(0, 8))
        for step_txt in (
            "1. Chọn Ảnh, Video hoặc Webcam.",
            "2. Chọn file dữ liệu ở cột phải.",
            "3. Bấm 'Bắt đầu nhận diện'.",
        ):
            ui_label(
                guide_box, step_txt, 8, TEXT, False, PRIMARY_SOFT,
                wraplength=164, justify="left"
            ).pack(anchor="w", pady=4)

        ui_label(
            sidebar, "Kết quả lưu tự động tại:\noutputs/ và outputs/logs/", 8, MUTED,
            bg=SURFACE, justify="left"
        ).pack(side="bottom", anchor="w", pady=(10, 0))

        # 3. CỘT PHẢI — BƯỚC 2: CHỌN DỮ LIỆU & CÀI ĐẶT AI (Rộng rãi, không dồn chữ)
        right_card, settings = self._create_card(body, pad_x=18, pad_y=20)
        right_card.configure(width=318)
        right_card.pack(side="right", fill="y")
        right_card.pack_propagate(False)

        make_step_header(settings, "02", "Chọn dữ liệu", "Chọn ảnh, video hoặc webcam")

        # Khối chọn Ảnh / Video
        self.source_block = tk.Frame(settings, bg=SURFACE)
        self.source_block.pack(fill="x", pady=(0, 8))
        ui_label(self.source_block, "", 9, MUTED, False, SURFACE, textvariable=self.input_title_var).pack(anchor="w", pady=(0, 6))
        self.source_entry = self._entry(self.source_block, self.source_var)
        self.source_entry.pack(fill="x", ipady=8)

        self.browse_source_button = RoundedButton(
            self.source_block,
            "🖼   Chọn 1 file ảnh",
            self._browse_source,
            bg=PRIMARY_SOFT,
            hover_bg=PRIMARY_SOFT_HOVER,
            fg=PRIMARY,
            border_color=PRIMARY,
            radius=13,
            height=42,
            font_size=9,
        )
        self.browse_source_button.pack(fill="x", pady=(14, 10))

        self.browse_folder_button = RoundedButton(
            self.source_block,
            "📁   Hoặc chọn thư mục ảnh",
            self._browse_folder,
            bg=SURFACE_ALT,
            hover_bg=SURFACE_HOVER,
            fg=TEXT,
            border_color=BORDER,
            radius=13,
            height=40,
            font_size=9,
            bold=False,
        )
        self.browse_folder_button.pack(fill="x", pady=(0, 4))

        # Khối chọn Webcam
        self.camera_block = tk.Frame(settings, bg=SURFACE)
        ui_label(self.camera_block, "Số thứ tự Webcam (mặc định là 0)", 9, MUTED, False, SURFACE).pack(anchor="w", pady=(0, 6))
        self.camera_entry = self._entry(self.camera_block, self.camera_var)
        self.camera_entry.pack(fill="x", ipady=8)
        tk.Checkbutton(
            self.camera_block,
            text="Tự động lưu video quay được (.mp4)",
            variable=self.record_var,
            bg=SURFACE,
            fg=TEXT,
            selectcolor=SURFACE,
            activebackground=SURFACE,
            font=(FONT, 9),
        ).pack(anchor="w", pady=(14, 6))

        self.divider_ai = tk.Frame(settings, bg=BORDER, height=1)
        self.divider_ai.pack(fill="x", pady=20)

        # Cài đặt AI
        make_step_header(settings, "AI", "Cài đặt nhận diện", "Đã cấu hình sẵn, không cần chỉnh")

        ui_label(settings, "Tệp mô hình YOLO (.pt)", 8, MUTED, True, SURFACE).pack(anchor="w")
        model_row = tk.Frame(settings, bg=SURFACE)
        model_row.pack(fill="x", pady=(6, 4))
        self.model_entry = self._entry(model_row, self.model_var)
        self.model_entry.pack(side="left", fill="x", expand=True, ipady=7, padx=(0, 10))
        self.btn_browse_model = RoundedButton(
            model_row,
            "Đổi",
            self._browse_model,
            bg=SURFACE_ALT,
            hover_bg=SURFACE_HOVER,
            fg=TEXT,
            border_color=BORDER,
            radius=11,
            width=60,
            height=36,
            font_size=9,
        )
        self.btn_browse_model.pack(side="right")

        self.model_status_lbl = ui_label(settings, "", 8, PRIMARY, True, SURFACE, textvariable=self.model_info_var)
        self.model_status_lbl.pack(anchor="w", pady=(4, 20))

        conf_head = tk.Frame(settings, bg=SURFACE)
        conf_head.pack(fill="x", pady=(0, 4))
        ui_label(conf_head, "Ngưỡng tin cậy (Confidence)", 8, MUTED, True, SURFACE).pack(side="left")
        ui_label(
            conf_head, "", 9, PRIMARY, True, PRIMARY_SOFT,
            textvariable=self.conf_label_var, padx=10, pady=2
        ).pack(side="right")

        self.conf_scale = tk.Scale(
            settings,
            from_=0.10,
            to=0.90,
            resolution=0.01,
            orient="horizontal",
            variable=self.conf_var,
            bg=SURFACE,
            fg=TEXT,
            troughcolor=BORDER,
            activebackground=PRIMARY,
            highlightthickness=0,
            bd=0,
            showvalue=False,
            sliderrelief="flat",
        )
        self.conf_scale.pack(fill="x", pady=(4, 2))

        conf_hint = tk.Frame(settings, bg=SURFACE)
        conf_hint.pack(fill="x")
        ui_label(conf_hint, "Nhạy hơn", 8, MUTED, False, SURFACE).pack(side="left")
        ui_label(conf_hint, "Chính xác hơn", 8, MUTED, False, SURFACE).pack(side="right")

        # 4. CỘT GIỮA — THANH NÚT THƯA THOÁNG -> MÀN HÌNH NHẬN DIỆN TO RÕ -> 4 Ô KQ -> NHẬT KÝ GỌN
        center = tk.Frame(body, bg=BG)
        center.pack(side="left", fill="both", expand=True, padx=18)

        # Thanh nút điều khiển tách nhóm trái/phải tạo khoảng thở thông thoáng
        action_card, action_bar = self._create_card(center, pad_x=16, pad_y=12)
        action_card.pack(fill="x", pady=(0, 14))

        self.start_button = RoundedButton(
            action_bar,
            "▶   Bắt đầu nhận diện",
            self._start,
            bg=PRIMARY,
            hover_bg=PRIMARY_HOVER,
            fg="#FFFFFF",
            radius=13,
            width=192,
            height=42,
            font_size=10,
        )
        self.start_button.pack(side="left", padx=(0, 14))

        self.stop_button = RoundedButton(
            action_bar,
            "■   Dừng lại",
            self._stop,
            bg=RED,
            hover_bg=RED_HOVER,
            fg="#FFFFFF",
            radius=13,
            width=120,
            height=42,
            font_size=10,
            state="disabled",
        )
        self.stop_button.pack(side="left")

        # Đẩy nút Mở thư mục KQ sang hẳn góc phải để tách biệt khỏi nút chạy/dừng
        self.open_out_button = RoundedButton(
            action_bar,
            "📂   Mở thư mục KQ",
            self._open_outputs,
            bg=SURFACE_ALT,
            hover_bg=SURFACE_HOVER,
            fg=TEXT,
            border_color=BORDER,
            radius=13,
            width=164,
            height=42,
            font_size=9,
        )
        self.open_out_button.pack(side="right")

        # Khung Màn hình nhận diện lớn và rõ nét (viền trắng gọn 10px)
        preview_card, preview_inner = self._create_card(center, pad_x=10, pad_y=10)
        preview_card.pack(fill="both", expand=True, pady=(0, 14))

        p_head = tk.Frame(preview_inner, bg=SURFACE)
        p_head.pack(fill="x", pady=(0, 8))
        ui_label(p_head, "Màn hình nhận diện", 10, TEXT, True, SURFACE).pack(side="left", padx=2)
        self.small_status = ui_label(p_head, "Chế độ: Ảnh", 8, PRIMARY, True, PRIMARY_SOFT, padx=12, pady=3)
        self.small_status.pack(side="right")

        self.canvas = tk.Canvas(preview_inner, bg=CANVAS_DARK, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda *_: self._render_frame())

        ui_label(
            preview_inner, "", 8, MUTED, False, SURFACE,
            textvariable=self.frame_info_var, anchor="w"
        ).pack(fill="x", pady=(8, 0), padx=2)

        # Hàng 4 ô Kết quả (KQ) tách thưa đều nhau
        statrow = tk.Frame(center, bg=BG)
        statrow.pack(fill="x", pady=(0, 14))
        for idx, (title, variable, color) in enumerate([
            ("ĐỘI MŨ", self.count_helmet_var, PRIMARY),
            ("KHÔNG ĐỘI MŨ", self.count_nohelmet_var, RED),
            ("TỐC ĐỘ (FPS)", self.count_fps_var, BLUE),
            ("ẢNH / FRAME", self.count_processed_var, YELLOW),
        ]):
            card, box = self._create_card(statrow, pad_x=14, pad_y=10)
            card.pack(side="left", fill="both", expand=True, padx=(0 if idx == 0 else 7, 0 if idx == 3 else 7))
            ui_label(box, title, 8, MUTED, True, SURFACE).pack(anchor="w")
            ui_label(box, "", 16, color, True, SURFACE, textvariable=variable).pack(anchor="w", pady=(3, 0))

        # Nhật ký gọn phía dưới (giữ cố định 3 dòng để không thu hẹp màn hình chính)
        log_card, log_inner = self._create_card(center, pad_x=12, pad_y=8)
        log_card.pack(fill="x")
        ui_label(log_inner, "Nhật ký trạng thái", 8, MUTED, True, SURFACE).pack(anchor="w", pady=(0, 4))
        self.log_widget = tk.Text(
            log_inner,
            bg=SURFACE_ALT,
            fg=TEXT,
            height=3,
            font=("Consolas", 8),
            relief="flat",
            bd=0,
            padx=10,
            pady=6,
            wrap="word",
            state="disabled",
        )
        self.log_widget.pack(fill="x")

        self._log("Hệ thống sẵn sàng. Chọn dữ liệu rồi nhấn 'Bắt đầu nhận diện'.")
        self._render_frame()

    def _entry(self, parent, variable):
        return tk.Entry(
            parent,
            textvariable=variable,
            bg=SURFACE_ALT,
            fg=TEXT,
            insertbackground=TEXT,
            selectbackground=PRIMARY_SOFT,
            relief="flat",
            bd=0,
            font=(FONT, 9),
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=PRIMARY,
        )

    def _set_small_status(self, text: str, kind: str = "normal"):
        if kind == "running":
            self.small_status.config(text=text, bg=BLUE_SOFT, fg=BLUE)
        elif kind == "error":
            self.small_status.config(text=text, bg=RED_SOFT, fg=RED)
        else:
            self.small_status.config(text=text, bg=PRIMARY_SOFT, fg=PRIMARY)

    def _select_mode(self, mode):
        if self.is_running:
            messagebox.showinfo("Đang chạy", "Vui lòng bấm nút 'Dừng lại' trước khi chuyển chế độ.")
            return
        if self.mode in self.source_by_mode:
            self.source_by_mode[self.mode] = self.source_var.get()
        self.mode = mode
        if mode in self.source_by_mode:
            self.source_var.set(self.source_by_mode[mode])

        for key, btn in self.mode_buttons.items():
            if key == mode:
                btn.set_style(bg=PRIMARY, hover_bg=PRIMARY_HOVER, fg="#FFFFFF", border_color=None)
            else:
                btn.set_style(bg=SURFACE_ALT, hover_bg=PRIMARY_SOFT, fg=TEXT, border_color=BORDER)

        if mode == "camera":
            self.source_block.pack_forget()
            self.camera_block.pack(fill="x", pady=(0, 8), before=self.divider_ai)
        else:
            self.camera_block.pack_forget()
            self.source_block.pack(fill="x", pady=(0, 8), before=self.divider_ai)
            if mode == "image":
                self.input_title_var.set("Ảnh hoặc thư mục ảnh")
                self.browse_source_button.set_style(text="🖼   Chọn 1 file ảnh")
                self.browse_folder_button.pack(fill="x", pady=(0, 4))
            else:
                self.input_title_var.set("Tệp video (.mp4, .avi...)")
                self.browse_source_button.set_style(text="🎬   Chọn file video")
                self.browse_folder_button.pack_forget()

        self._set_small_status(
            {"image": "Chế độ: Ảnh", "video": "Chế độ: Video", "camera": "Chế độ: Webcam"}[mode]
        )
        self.frame_info_var.set("Chọn dữ liệu ở cột phải rồi bấm 'Bắt đầu nhận diện'")
        self.frame_data = None
        self.preview_pil = None
        self._render_frame()

    def _browse_model(self):
        if self.is_running:
            return
        path = filedialog.askopenfilename(
            title="Chọn file mô hình YOLO (.pt)",
            filetypes=[("YOLO model", "*.pt"), ("Tất cả", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def _browse_source(self):
        if self.is_running:
            return
        types = (
            [("Tệp ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả", "*.*")]
            if self.mode == "image"
            else [("Tệp video", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("Tất cả", "*.*")]
        )
        path = filedialog.askopenfilename(title="Chọn dữ liệu cần nhận diện", filetypes=types)
        if path:
            self.source_var.set(path)
            if self.mode == "image":
                self._preview_selected_image(path)

    def _browse_folder(self):
        if self.is_running:
            return
        path = filedialog.askdirectory(title="Chọn thư mục chứa ảnh")
        if path:
            self.source_var.set(path)
            self.frame_data = None
            self.preview_pil = None
            self.frame_info_var.set(f"Đã chọn thư mục: {Path(path).name} — Bấm 'Bắt đầu nhận diện'")
            self._render_frame()

    def _preview_selected_image(self, path: str):
        try:
            self.preview_pil = Image.open(path).convert("RGB")
            self.frame_data = None
            self.frame_info_var.set(f"Xem trước: {Path(path).name} — Bấm 'Bắt đầu nhận diện' để chạy AI")
            self._render_frame()
        except Exception:
            self.preview_pil = None

    def _update_model_status(self):
        exists = resolve_path(self.model_var.get()).is_file()
        self.model_info_var.set("✔ Đã sẵn sàng chạy model" if exists else "✖ Chưa tìm thấy file .pt")
        self.model_status_lbl.config(fg=PRIMARY if exists else RED)

    def _log(self, message):
        self.log_widget.config(state="normal")
        self.log_widget.insert("end", "• " + str(message) + "\n")
        self.log_widget.see("end")
        self.log_widget.config(state="disabled")

    def _set_running(self, active):
        self.is_running = active
        self.start_button.set_style(state="disabled" if active else "normal")
        self.stop_button.set_style(state="normal" if active else "disabled")
        self.browse_source_button.set_style(state="disabled" if active else "normal")
        self.browse_folder_button.set_style(state="disabled" if active else "normal")
        self.btn_browse_model.set_style(state="disabled" if active else "normal")

        tk_state = "disabled" if active else "normal"
        self.model_entry.config(state=tk_state)
        self.source_entry.config(state=tk_state)
        self.camera_entry.config(state=tk_state)
        self.conf_scale.config(state=tk_state)

        if active:
            self.header_status.config(text="●  Đang nhận diện...", bg=BLUE_SOFT, fg=BLUE)
            self._set_small_status("Đang xử lý...", "running")
        else:
            self.header_status.config(text="●  Sẵn sàng sử dụng", bg=PRIMARY_SOFT, fg=PRIMARY)

    def _start(self):
        model = resolve_path(self.model_var.get())
        if not model.is_file():
            messagebox.showwarning(
                "Chưa có file mô hình AI",
                "Không tìm thấy tệp .pt.\nHãy bấm nút 'Đổi' ở cột bên phải để chọn tệp best.pt.",
            )
            return

        source, camera_id = "", 0
        if self.mode != "camera":
            source = str(resolve_path(self.source_var.get()))
            if not Path(source).exists():
                messagebox.showwarning(
                    "Chưa chọn dữ liệu",
                    f"Không tìm thấy ảnh/video tại:\n{source}\n\nHãy bấm nút chọn file ở cột bên phải trước.",
                )
                return
            if self.mode == "video" and not Path(source).is_file():
                messagebox.showwarning("Video không hợp lệ", "Vui lòng chọn một tệp video cụ thể (.mp4, .avi...).")
                return
        else:
            try:
                camera_id = int(self.camera_var.get())
                if camera_id < 0:
                    raise ValueError()
            except ValueError:
                messagebox.showwarning("Sai ID Webcam", "Số thứ tự webcam phải là số nguyên (thường là 0).")
                return

        cfg = GuiConfig(
            mode=self.mode,
            model=str(model),
            source=source,
            confidence=self.conf_var.get(),
            camera_id=camera_id,
            record_camera=self.record_var.get(),
            output_root=str(BASE / "outputs"),
        )
        self.stop_event.clear()
        with self.frame_lock:
            self.latest_frame = None
        self.preview_pil = None
        self.count_helmet_var.set("0")
        self.count_nohelmet_var.set("0")
        self.count_fps_var.set("—")
        self.count_processed_var.set("0")
        self._set_running(True)
        self._log(f"Bắt đầu chế độ {self.mode} (Confidence={cfg.confidence:.2f})")
        self.worker = Thread(target=self._worker_run, args=(cfg,), daemon=True)
        self.worker.start()

    def _worker_run(self, cfg):
        def on_frame(frame, counts, fps, index, total, source):
            with self.frame_lock:
                self.latest_frame = (frame, counts, fps, index, total, source)

        def on_message(message):
            self.events.put(("log", message))

        try:
            stats, csv_path = process(cfg, self.stop_event, on_frame, on_message)
            self.events.put(("done", stats, str(csv_path)))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _poll(self):
        if self.closing:
            return
        with self.frame_lock:
            packet = self.latest_frame
            self.latest_frame = None
        if packet is not None:
            frame, counts, fps, index, total, name = packet
            self.frame_data = frame
            self.preview_pil = None
            self._render_frame()
            h_cnt = counts.get("helmet", 0)
            nh_cnt = counts.get("no_helmet", 0)
            self.count_helmet_var.set(str(h_cnt))
            self.count_nohelmet_var.set(str(nh_cnt))
            self.count_fps_var.set(f"{fps:.1f}")
            self.count_processed_var.set(f"{index}/{total}" if total else str(index))
            self.frame_info_var.set(f"{name}  ·  Đội mũ: {h_cnt}  ·  Không đội mũ: {nh_cnt}")
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "log":
                    self._log(event[1])
                elif event[0] == "done":
                    stats, csv_path = event[1:]
                    self._set_running(False)
                    self._log(f"Hoàn tất: {stats.frames} ảnh/frame ({stats.elapsed_seconds:.1f}s)")
                    self._log(f"Đã lưu kết quả tại: {stats.output}")
                    self._log(f"Log CSV: {Path(csv_path).name}")
                    self._set_small_status("Đã hoàn tất")
                elif event[0] == "error":
                    self._set_running(False)
                    self._log("LỖI: " + event[1])
                    self._set_small_status("Có lỗi", "error")
                    messagebox.showerror("Không thể chạy nhận diện", event[1])
        except queue.Empty:
            pass
        self.after(50, self._poll)

    def _render_frame(self):
        if not hasattr(self, "canvas"):
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 20 or ch < 20:
            return
        self.canvas.delete("all")

        if self.frame_data is None and self.preview_pil is None:
            self.canvas.create_oval(
                cw / 2 - 28, ch / 2 - 62, cw / 2 + 28, ch / 2 - 6,
                fill="#1E293B", outline=PRIMARY, width=2
            )
            self.canvas.create_text(cw / 2, ch / 2 - 34, text="AI", fill="#5EEAD4", font=(FONT, 15, "bold"))
            self.canvas.create_text(
                cw / 2, ch / 2 + 18,
                text="Màn hình hiển thị kết quả",
                fill="#F8FAFC", font=(FONT, 12, "bold")
            )
            self.canvas.create_text(
                cw / 2, ch / 2 + 44,
                text="Chọn ảnh/video ở bên phải rồi bấm 'Bắt đầu nhận diện'",
                fill="#94A3B8", font=(FONT, 9)
            )
            return

        if self.frame_data is not None:
            import cv2
            rgb = cv2.cvtColor(self.frame_data, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
        else:
            image = self.preview_pil

        # Tự động phóng to / thu nhỏ đúng tỷ lệ để lấp đầy tối đa màn hình nhận diện
        iw, ih = image.size
        scale = min((cw - 4) / iw, (ch - 4) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resample = Image.Resampling.BILINEAR if (self.is_running and self.mode != "image") else Image.Resampling.LANCZOS
        resized = image.resize((nw, nh), resample)

        self.photo = ImageTk.PhotoImage(image=resized, master=self)
        self.canvas.create_image(cw / 2, ch / 2, image=self.photo, anchor="center")

    def _stop(self):
        if self.is_running:
            self.stop_event.set()
            self._log("Đang dừng phiên nhận diện...")
            self._set_small_status("Đang dừng...", "running")
            self.stop_button.set_style(state="disabled")

    def _open_outputs(self):
        output = BASE / "outputs"
        output.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(output))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(output)])
            else:
                subprocess.Popen(["xdg-open", str(output)])
        except (OSError, AttributeError) as exc:
            messagebox.showinfo("Thư mục kết quả", f"Bạn có thể mở thủ công:\n{output}\n\n{exc}")

    def _on_close(self):
        if self.is_running:
            if not messagebox.askyesno("Thoát chương trình", "Chương trình đang nhận diện.\nDừng và thoát?"):
                return
            self.stop_event.set()
            self._wait_close()
        else:
            self.closing = True
            self.destroy()

    def _wait_close(self):
        if self.worker is not None and self.worker.is_alive():
            self.after(100, self._wait_close)
        else:
            self.closing = True
            self.destroy()


def main():
    enable_windows_dpi()
    HelmetApp().mainloop()


if __name__ == "__main__":
    main()