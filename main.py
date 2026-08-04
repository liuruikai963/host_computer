from __future__ import annotations

import csv
import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from algorithm_interface import AlgorithmParams, LineFitResult
from algorithms import CarLineFitAlgorithm, MyCarLineFitAlgorithm
from image_io import adapt_image, gray_to_ppm, list_bmp_files, list_image_groups, load_bmp_gray
from sd_record_window import SDRecordWindow


APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET = os.path.join(APP_DIR, "PVC")
ANNOTATION_DIR = os.path.join(APP_DIR, "annotations")
ANNOTATION_STORE = os.path.join(ANNOTATION_DIR, "centerline_annotations.json")


class HostComputerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("智能车赛道识别上位机")
        self.geometry("1360x820")
        self.minsize(1080, 680)
        self.configure(background="#edf0f1")

        self.algorithm = MyCarLineFitAlgorithm()      # 默认使用 MyCar 算法
        self.algorithm_mycar = MyCarLineFitAlgorithm()
        self.algorithm_var = tk.StringVar()           # UI 下拉框绑定的变量
        self.algo_index = 1                           # 0=原始, 1=MyCar
        self.dataset_root = DEFAULT_DATASET if os.path.isdir(DEFAULT_DATASET) else APP_DIR
        self.groups: list[str] = []
        self.files: list[str] = []
        self.current_index = 0
        self.playing = False
        self.loaded_gray: list[list[int]] | None = None
        self.result: LineFitResult | None = None
        self.photo: tk.PhotoImage | None = None
        self.image_render_rect: tuple[int, int, int, int, int] | None = None
        self.annotations: dict[str, dict[int, int]] = {}
        self.annotation_history: dict[str, list[dict[int, int]]] = {}
        self.annotation_stroke_active = False
        self.annotation_last_point: tuple[int, int] | None = None

        self._build_vars()
        self._load_annotations()
        self._configure_style()
        self._build_ui()
        self._load_groups()

    def _open_sd_record(self) -> None:
        """打开 MCU SD 训练记录的串口接收和逐帧回放窗口。"""
        SDRecordWindow(self)

    def _build_vars(self) -> None:
        self.group_var = tk.StringVar()
        self.status_var = tk.StringVar(value="就绪")
        self.adapt_mode_var = tk.StringVar(value="stretch")
        self.white_is_road_var = tk.BooleanVar(value=True)
        self.overlay_var = tk.BooleanVar(value=True)
        self.rotate_display_var = tk.BooleanVar(value=True)
        self.show_left_edge_var = tk.BooleanVar(value=True)
        self.show_right_edge_var = tk.BooleanVar(value=True)
        self.show_center_line_var = tk.BooleanVar(value=True)
        self.show_left_longest_var = tk.BooleanVar(value=True)
        self.show_right_longest_var = tk.BooleanVar(value=True)
        self.show_cross_repair_var = tk.BooleanVar(value=True)
        self.show_road_target_var = tk.BooleanVar(value=True)
        self.show_cross_turn_points_var = tk.BooleanVar(value=True)

        self.width_var = tk.IntVar(value=188)
        self.height_var = tk.IntVar(value=120)
        self.block_var = tk.IntVar(value=3)
        self.search_var = tk.IntVar(value=15)
        self.smooth_var = tk.IntVar(value=3)
        self.outlier_var = tk.IntVar(value=5)
        self.near_rows_var = tk.IntVar(value=50)
        self.forward_weight_var = tk.DoubleVar(value=0.6)
        self.valid_width_var = tk.IntVar(value=10)
        self.frame_var = tk.StringVar(value="等待加载图像")
        self.frame_position_var = tk.StringVar(value="未加载帧")
        self.frame_jump_var = tk.StringVar(value="1")
        self.frame_slider_var = tk.DoubleVar(value=1)
        self.play_speed_var = tk.StringVar(value="1.0x")
        self.deviation_var = tk.StringVar(value="-- px")
        self.road_type_var = tk.StringVar(value="等待识别")
        self.road_slope_var = tk.StringVar(value="斜率：--")
        self.road_fit_rows_var = tk.StringVar(value="拟合行：--")
        self.road_short_threshold_var = tk.DoubleVar(value=0.20)
        self.road_curve_threshold_var = tk.DoubleVar(value=0.75)
        self.valid_var = tk.StringVar(value="待识别")
        self.weight_text_var = tk.StringVar(value="60%")
        self.annotation_mode_var = tk.BooleanVar(value=False)
        self.annotation_visible_var = tk.BooleanVar(value=False)
        self.annotation_status_var = tk.StringVar(value="开启后在图中按住左键绘制")
        # MCU 运动控制参数（从 config.c 同步）
        self.mcu_cruise_speed = 13
        self.mcu_k_steer = 0.25
        self.mcu_curve_slow = 20
        self.mcu_near_rows = 50

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("App.TFrame", background="#edf0f1")
        style.configure("Sidebar.TFrame", background="#f7f8f8")
        style.configure("Workspace.TFrame", background="#edf0f1")
        style.configure("Header.TFrame", background="#f7f8f8")
        style.configure("Toolbar.TFrame", background="#f7f8f8")
        style.configure("TLabel", background="#f7f8f8", foreground="#273740", font=("Microsoft YaHei UI", 10))
        style.configure("HeaderTitle.TLabel", background="#f7f8f8", foreground="#22323a", font=("Microsoft YaHei UI", 16, "bold"))
        style.configure("HeaderSub.TLabel", background="#f7f8f8", foreground="#71818a", font=("Microsoft YaHei UI", 9))
        style.configure("HeaderMeta.TLabel", background="#e1eef0", foreground="#266c78", font=("Microsoft YaHei UI", 9))
        style.configure("Section.TLabel", background="#f7f8f8", foreground="#357280", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("ViewerTitle.TLabel", background="#f9fafa", foreground="#22323a", font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("Muted.TLabel", background="#f7f8f8", foreground="#71818a", font=("Microsoft YaHei UI", 9))
        style.configure("TLabelframe", background="#f7f8f8", bordercolor="#d1dcdf", relief="solid")
        style.configure("TLabelframe.Label", background="#f7f8f8", foreground="#357280", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("TButton", background="#fbfcfc", foreground="#2a3b43", bordercolor="#cbd7da", focusthickness=0, padding=(9, 6), font=("Microsoft YaHei UI", 10))
        style.map("TButton", background=[("active", "#e7eff0"), ("pressed", "#dce8ea")])
        style.configure("Primary.TButton", background="#167d89", foreground="#ffffff", bordercolor="#167d89")
        style.map("Primary.TButton", background=[("active", "#2694a0"), ("pressed", "#106874")])
        style.configure("Nav.TButton", padding=(7, 5))
        style.configure("TCombobox", fieldbackground="#fcfdfd", background="#fcfdfd", foreground="#273740", bordercolor="#cbd7da", arrowcolor="#357280", padding=4)
        style.map("TCombobox", fieldbackground=[("readonly", "#fcfdfd")], foreground=[("readonly", "#273740")])
        style.configure("TSpinbox", fieldbackground="#fcfdfd", background="#fcfdfd", foreground="#273740", bordercolor="#cbd7da", arrowsize=12)
        style.configure("TCheckbutton", background="#f7f8f8", foreground="#40535c", font=("Microsoft YaHei UI", 9), focuscolor="#f7f8f8")
        style.map("TCheckbutton", background=[("active", "#f7f8f8")], foreground=[("active", "#22323a")])
        style.configure("Horizontal.TScale", background="#f7f8f8", troughcolor="#d5e0e2", sliderlength=18)
        style.configure("Annotation.TCheckbutton", background="#f7f8f8", foreground="#8a315f", font=("Microsoft YaHei UI", 10, "bold"), focuscolor="#f7f8f8")
        style.map("Annotation.TCheckbutton", background=[("active", "#f7f8f8")], foreground=[("active", "#a53270")])

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, style="Header.TFrame", padding=(20, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="赛道识别工作台", style="HeaderTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Button(header, text="SD 记录回放", style="Primary.TButton", command=self._open_sd_record).grid(row=0, column=1, rowspan=2, sticky="e", padx=12)
        ttk.Label(header, text="视觉拟合 · 参数调试 · 数据导出", style="HeaderSub.TLabel").grid(row=1, column=0, sticky="w", pady=(1, 0))
        ttk.Label(header, text="PVC 赛道算法", style="HeaderMeta.TLabel", padding=(10, 4)).grid(row=0, column=2, rowspan=2, sticky="e")

        content = ttk.Frame(self, style="App.TFrame")
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        left = ttk.Frame(content, style="Sidebar.TFrame", padding=(14, 14, 12, 14), width=320)
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_propagate(False)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(7, weight=1)

        viewer = ttk.Frame(content, style="Workspace.TFrame", padding=(0, 14, 14, 14))
        viewer.grid(row=0, column=1, sticky="nsew")
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(2, weight=1)

        controls = ttk.LabelFrame(left, text="数据集", padding=10)
        controls.grid(row=0, column=0, sticky="ew")
        ttk.Button(controls, text="打开数据集文件夹", style="Primary.TButton", command=self._choose_dataset).grid(row=0, column=0, sticky="ew")
        self.group_combo = ttk.Combobox(controls, textvariable=self.group_var, state="readonly", width=28)
        self.group_combo.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        controls.columnconfigure(0, weight=1)
        self.group_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_files_for_group())

        nav = ttk.LabelFrame(left, text="帧控制", padding=10)
        nav.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(nav, text="上一帧", style="Nav.TButton", command=lambda: self._move_frame(-1)).grid(row=0, column=0, sticky="ew")
        ttk.Button(nav, text="下一帧", style="Nav.TButton", command=lambda: self._move_frame(1)).grid(row=0, column=1, sticky="ew", padx=5)
        self.play_button = ttk.Button(nav, text="播放", style="Primary.TButton", command=self._toggle_play)
        self.play_button.grid(row=0, column=2, sticky="ew")
        ttk.Label(nav, textvariable=self.frame_position_var, style="Muted.TLabel").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        self.frame_jump_spin = ttk.Spinbox(
            nav, from_=1, to=1, textvariable=self.frame_jump_var, width=7,
            command=self._jump_to_frame,
        )
        self.frame_jump_spin.grid(row=1, column=2, sticky="ew", pady=(8, 0))
        self.frame_jump_spin.bind("<Return>", lambda _e: self._jump_to_frame())
        self.frame_jump_spin.bind("<FocusOut>", lambda _e: self._jump_to_frame())
        self.frame_slider = ttk.Scale(
            nav, from_=1, to=1, variable=self.frame_slider_var,
            command=self._preview_slider_frame,
        )
        self.frame_slider.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(7, 0))
        self.frame_slider.bind("<ButtonRelease-1>", lambda _e: self._jump_to_slider_frame())
        self.frame_slider.bind("<KeyRelease>", lambda _e: self._jump_to_slider_frame())
        ttk.Label(nav, text="播放速度", style="Muted.TLabel").grid(row=3, column=0, sticky="w", pady=(7, 0))
        self.play_speed_combo = ttk.Combobox(
            nav,
            textvariable=self.play_speed_var,
            values=("0.25x", "0.5x", "0.75x", "1.0x", "1.5x", "2.0x", "3.0x", "4.0x"),
            state="readonly",
            width=8,
        )
        self.play_speed_combo.grid(row=3, column=1, columnspan=2, sticky="ew", pady=(7, 0))
        for i in range(3):
            nav.columnconfigure(i, weight=1)

        options = ttk.LabelFrame(left, text="图像", padding=10)
        options.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(options, text="显示适配", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Combobox(options, textvariable=self.adapt_mode_var, values=("stretch", "pad_crop", "original"), state="readonly", width=12).grid(row=0, column=1, sticky="ew")
        ttk.Checkbutton(options, text="白色为赛道", variable=self.white_is_road_var, command=self._refresh).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(
            options, text="显示识别线", variable=self.overlay_var, command=self._render
        ).grid(row=2, column=0, sticky="w")
        ttk.Checkbutton(
            options, text="旋转180°显示", variable=self.rotate_display_var, command=self._render
        ).grid(row=2, column=1, sticky="w")
        line_options = ttk.Frame(options, style="Sidebar.TFrame", padding=(0, 6, 0, 2))
        line_options.grid(row=3, column=0, columnspan=2, sticky="ew")
        line_groups = (
            ("边界", ("左边界", self.show_left_edge_var), ("右边界", self.show_right_edge_var)),
            ("路径", ("中线", self.show_center_line_var), ("十字补线", self.show_cross_repair_var)),
            ("最长白列", ("左侧", self.show_left_longest_var), ("右侧", self.show_right_longest_var)),
            ("辅助", ("路口目标", self.show_road_target_var), ("十字拐点", self.show_cross_turn_points_var)),
        )
        for row, (group, first, second) in enumerate(line_groups):
            ttk.Label(line_options, text=group, style="Muted.TLabel", width=7).grid(
                row=row, column=0, sticky="w", pady=1
            )
            ttk.Checkbutton(
                line_options, text=first[0], variable=first[1], command=self._render
            ).grid(row=row, column=1, sticky="w", padx=(4, 10), pady=1)
            if second is not None:
                ttk.Checkbutton(
                    line_options, text=second[0], variable=second[1], command=self._render
                ).grid(row=row, column=2, sticky="w", pady=1)
        line_options.columnconfigure(1, weight=1, uniform="line_switch")
        line_options.columnconfigure(2, weight=1, uniform="line_switch")
        ttk.Label(options, text="算法", style="Muted.TLabel").grid(row=4, column=0, sticky="w", pady=(8, 0))
        self.algo_combo = ttk.Combobox(
            options, textvariable=self.algorithm_var,
            values=("PVC 原始算法", "MyCar算法"),
            state="readonly", width=18,
        )
        self.algo_combo.grid(row=4, column=1, sticky="ew", pady=(8, 0))
        self.algo_combo.current(1)
        self.algo_combo.bind("<<ComboboxSelected>>", lambda _e: self._switch_algorithm())
        options.columnconfigure(1, weight=1)

        road_panel = ttk.LabelFrame(left, text="道路判断", padding=10)
        road_panel.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self.road_type_value = tk.Label(
            road_panel, textvariable=self.road_type_var,
            bg="#e8eff1", fg="#4d6872",
            font=("Microsoft YaHei UI", 12, "bold"), padx=9, pady=5,
        )
        self.road_type_value.grid(row=0, column=0, columnspan=3, sticky="ew")
        ttk.Label(road_panel, textvariable=self.road_slope_var, style="Muted.TLabel").grid(
            row=1, column=0, sticky="w", pady=(7, 0)
        )
        ttk.Label(road_panel, textvariable=self.road_fit_rows_var, style="Muted.TLabel").grid(
            row=1, column=2, sticky="e", pady=(7, 0)
        )
        ttk.Label(road_panel, text="直道/短直", style="Muted.TLabel").grid(
            row=2, column=0, sticky="w", pady=(7, 0)
        )
        self._float_spin(road_panel, self.road_short_threshold_var, 0.01, 3.00, 2, 1)
        ttk.Label(road_panel, text="短直/弯道", style="Muted.TLabel").grid(
            row=3, column=0, sticky="w", pady=(5, 0)
        )
        self._float_spin(road_panel, self.road_curve_threshold_var, 0.01, 3.00, 3, 1)
        ttk.Label(
            road_panel, text="|斜率| 小于第一阈值为直道", style="Muted.TLabel"
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(7, 0))
        road_panel.columnconfigure(1, weight=1)

        params = ttk.LabelFrame(left, text="算法参数", padding=10)
        params.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self._spin(params, "宽度", self.width_var, 40, 400, 0)
        self._spin(params, "高度", self.height_var, 30, 300, 1)
        self._spin(params, "Otsu分块", self.block_var, 1, 8, 2)
        self._spin(params, "搜索窗口", self.search_var, 1, 80, 3)
        self._spin(params, "平滑窗口", self.smooth_var, 3, 15, 4)
        self._spin(params, "离群阈值", self.outlier_var, 0, 60, 5)
        self._spin(params, "近处行数", self.near_rows_var, 1, 200, 6)
        self._spin(params, "最小宽度", self.valid_width_var, 1, 120, 7)
        ttk.Label(params, text="近处权重", style="Muted.TLabel").grid(row=8, column=0, sticky="w")
        ttk.Scale(params, from_=0.0, to=1.0, variable=self.forward_weight_var, command=self._on_weight_changed).grid(row=8, column=1, sticky="ew")
        ttk.Label(params, textvariable=self.weight_text_var, style="Muted.TLabel", width=5).grid(row=8, column=2, padx=(6, 0))
        params.columnconfigure(1, weight=1)

        actions = ttk.LabelFrame(left, text="导出", padding=10)
        actions.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(actions, text="导出当前帧 CSV", command=self._export_current_csv).grid(row=0, column=0, sticky="ew")
        ttk.Button(actions, text="批量导出当前组", command=self._batch_export_group).grid(row=1, column=0, sticky="ew", pady=(6, 0))
        actions.columnconfigure(0, weight=1)

        ttk.Label(left, text="帧列表", style="Section.TLabel").grid(row=6, column=0, sticky="w", pady=(14, 5))
        self.file_list = tk.Listbox(left, borderwidth=0, highlightthickness=1, highlightbackground="#d1dcdf", highlightcolor="#167d89", background="#fcfdfd", foreground="#40535c", selectbackground="#d8eef0", selectforeground="#214954", activestyle="none", font=("Consolas", 10), exportselection=False)
        self.file_list.grid(row=7, column=0, sticky="nsew")
        self.file_list.bind("<<ListboxSelect>>", self._on_file_selected)

        viewer_head = ttk.Frame(viewer, style="Toolbar.TFrame", padding=(14, 10))
        viewer_head.grid(row=0, column=0, sticky="ew")
        viewer_head.columnconfigure(1, weight=1)
        ttk.Label(viewer_head, text="实时赛道视图", style="ViewerTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(viewer_head, textvariable=self.frame_var, style="Muted.TLabel").grid(row=0, column=1, sticky="w", padx=(14, 0))
        metrics = ttk.Frame(viewer_head, style="Toolbar.TFrame")
        metrics.grid(row=0, column=2, sticky="e")
        ttk.Label(metrics, text="偏差", style="Muted.TLabel").grid(row=0, column=0, sticky="e")
        self.deviation_value = tk.Label(metrics, textvariable=self.deviation_var, bg="#e1f0f3", fg="#216b7b", font=("Microsoft YaHei UI", 11, "bold"), padx=9, pady=3)
        self.deviation_value.grid(row=0, column=1, padx=(5, 12))
        ttk.Label(metrics, text="状态", style="Muted.TLabel").grid(row=0, column=2, sticky="e")
        self.valid_value = tk.Label(metrics, textvariable=self.valid_var, bg="#e5f3eb", fg="#287248", font=("Microsoft YaHei UI", 10, "bold"), padx=9, pady=4)
        self.valid_value.grid(row=0, column=3, padx=(5, 0))

        annotation_bar = ttk.Frame(viewer, style="Toolbar.TFrame", padding=(14, 7))
        annotation_bar.grid(row=1, column=0, sticky="ew", pady=(1, 0))
        annotation_bar.columnconfigure(7, weight=1)
        ttk.Checkbutton(
            annotation_bar,
            text="人工标注中线",
            variable=self.annotation_mode_var,
            style="Annotation.TCheckbutton",
            command=self._toggle_annotation_mode,
        ).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(
            annotation_bar,
            text="显示人工中线",
            variable=self.annotation_visible_var,
            command=self._toggle_annotation_visibility,
        ).grid(row=0, column=1, sticky="w", padx=(12, 4))
        ttk.Button(annotation_bar, text="撤销", style="Nav.TButton", command=self._undo_annotation).grid(row=0, column=2, padx=4)
        ttk.Button(annotation_bar, text="复制上一帧", style="Nav.TButton", command=self._copy_previous_annotation).grid(row=0, column=3, padx=4)
        ttk.Button(annotation_bar, text="清空本帧", style="Nav.TButton", command=self._clear_annotation).grid(row=0, column=4, padx=4)
        ttk.Button(annotation_bar, text="导出标注 CSV", command=self._export_annotations_csv).grid(row=0, column=5, padx=(4, 12))
        ttk.Label(annotation_bar, textvariable=self.annotation_status_var, style="Muted.TLabel").grid(row=0, column=7, sticky="e")

        self.canvas = tk.Canvas(viewer, background="#202a30", highlightthickness=1, highlightbackground="#cbd7da", highlightcolor="#167d89")
        self.canvas.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        self.canvas.bind("<Configure>", lambda _e: self._render())
        self.canvas.bind("<ButtonPress-1>", self._annotation_press)
        self.canvas.bind("<B1-Motion>", self._annotation_drag)
        self.canvas.bind("<ButtonRelease-1>", self._annotation_release)
        self.canvas.bind("<Button-3>", lambda _e: self._undo_annotation())
        self.bind("<Control-z>", lambda _e: self._undo_annotation())
        self.info = ttk.Label(viewer, textvariable=self.status_var, style="Muted.TLabel", anchor="w")
        self.info.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.mcu_info = ttk.Label(viewer, style="Muted.TLabel", anchor="w")
        self.mcu_info.grid(row=4, column=0, sticky="ew", pady=(2, 4))

    def _spin(self, parent: ttk.Frame, label: str, var: tk.Variable, frm: int, to: int, row: int) -> None:
        ttk.Label(parent, text=label, style="Muted.TLabel").grid(row=row, column=0, sticky="w")
        spin = ttk.Spinbox(parent, from_=frm, to=to, textvariable=var, width=8, command=self._refresh)
        spin.grid(row=row, column=1, sticky="ew")
        spin.bind("<Return>", lambda _e: self._refresh())
        spin.bind("<FocusOut>", lambda _e: self._refresh())

    def _float_spin(
        self, parent: ttk.Frame, var: tk.DoubleVar,
        frm: float, to: float, row: int, column: int,
    ) -> None:
        spin = ttk.Spinbox(
            parent, from_=frm, to=to, increment=0.05,
            textvariable=var, width=7, command=self._update_road_panel,
        )
        spin.grid(row=row, column=column, sticky="ew", pady=(7 if row == 2 else 5, 0))
        spin.bind("<Return>", lambda _e: self._update_road_panel())
        spin.bind("<FocusOut>", lambda _e: self._update_road_panel())

    def _update_road_panel(self) -> None:
        if self.result is None or self.result.road_slope is None:
            self.road_type_var.set("等待识别")
            self.road_slope_var.set("斜率：--")
            self.road_fit_rows_var.set("拟合行：--")
            self.road_type_value.configure(bg="#e8eff1", fg="#4d6872")
            return

        short_threshold = self.road_short_threshold_var.get()
        curve_threshold = self.road_curve_threshold_var.get()
        slope = self.result.road_slope
        abs_slope = abs(slope)
        self.road_slope_var.set(f"斜率：{slope:+.3f}   |斜率|：{abs_slope:.3f}")
        self.road_fit_rows_var.set(f"拟合行：{self.result.slope_fit_rows}")

        if short_threshold <= 0 or curve_threshold <= short_threshold:
            self.road_type_var.set("阈值设置错误")
            self.road_type_value.configure(bg="#f9ead9", fg="#a15a16")
            return
        if abs_slope < short_threshold:
            road_type, bg, fg = "直道", "#e5f3eb", "#287248"
        elif abs_slope < curve_threshold:
            road_type, bg, fg = "短直道", "#fff1d6", "#95611b"
        else:
            road_type, bg, fg = "弯道", "#f8e4e8", "#a13a4b"
        if self.result.cross_active:
            road_type += " · 十字补线"
        self.road_type_var.set(road_type)
        self.road_type_value.configure(bg=bg, fg=fg)

    def _on_weight_changed(self, _value: str) -> None:
        self.weight_text_var.set(f"{self.forward_weight_var.get():.0%}")
        self._refresh()

    def _switch_algorithm(self) -> None:
        """切换识别算法（PVC 原始 / MyCar 精简），重置状态并刷新当前帧。"""
        idx = self.algo_combo.current()
        self.algo_index = idx
        if idx == 0:
            self.algorithm = CarLineFitAlgorithm()
        else:
            self.algorithm = MyCarLineFitAlgorithm()
        self.algorithm.reset()
        self._load_current_frame()

    def _choose_dataset(self) -> None:
        folder = filedialog.askdirectory(initialdir=self.dataset_root, title="选择 PVC 数据集文件夹")
        if folder:
            self.dataset_root = folder
            self._load_groups()

    def _load_groups(self) -> None:
        self.groups = list_image_groups(self.dataset_root)
        if not self.groups and os.path.isdir(self.dataset_root):
            self.groups = [self.dataset_root]
        labels = [os.path.relpath(group, self.dataset_root) for group in self.groups]
        labels = ["." if label == "." else label for label in labels]
        self.group_combo["values"] = labels
        if self.groups:
            self.group_combo.current(0)
            self._load_files_for_group()
        else:
            self.files = []
            self.file_list.delete(0, tk.END)
            self.status_var.set("未找到 BMP 图像")

    def _load_files_for_group(self) -> None:
        idx = self.group_combo.current()
        if idx < 0 or idx >= len(self.groups):
            return
        self.files = list_bmp_files(self.groups[idx])
        self.algorithm.reset()
        self.current_index = 0
        self.frame_jump_spin.configure(to=max(1, len(self.files)))
        self.frame_slider.configure(to=max(1, len(self.files)))
        self.frame_jump_var.set("1")
        self.frame_slider_var.set(1)
        self.file_list.delete(0, tk.END)
        for path in self.files:
            marker = "[标] " if self.annotations.get(self._annotation_key(path)) else ""
            self.file_list.insert(tk.END, marker + os.path.basename(path))
        if self.files:
            self.file_list.selection_set(0)
            self._load_current_frame()

    def _on_file_selected(self, _event: tk.Event) -> None:
        selection = self.file_list.curselection()
        if selection:
            target = int(selection[0])
            if abs(target - self.current_index) > 1:
                self.algorithm.reset()
            self.current_index = target
            self._load_current_frame()

    def _move_frame(self, delta: int) -> None:
        if not self.files:
            return
        target = (self.current_index + delta) % len(self.files)
        if abs(target - self.current_index) > 1:
            self.algorithm.reset()
        self.current_index = target
        self.file_list.selection_clear(0, tk.END)
        self.file_list.selection_set(self.current_index)
        self.file_list.see(self.current_index)
        self._load_current_frame()

    def _jump_to_frame(self) -> None:
        if not self.files:
            return
        try:
            target = int(self.frame_jump_var.get()) - 1
        except tk.TclError:
            target = self.current_index
        except ValueError:
            target = self.current_index
        target = max(0, min(len(self.files) - 1, target))
        if abs(target - self.current_index) > 1:
            self.algorithm.reset()
        self.current_index = target
        self.file_list.selection_clear(0, tk.END)
        self.file_list.selection_set(self.current_index)
        self.file_list.see(self.current_index)
        self._load_current_frame()

    def _preview_slider_frame(self, value: str) -> None:
        if not self.files:
            return
        target = max(1, min(len(self.files), int(round(float(value)))))
        self.frame_jump_var.set(str(target))
        self.frame_position_var.set(f"第 {target} / {len(self.files)} 张")

    def _jump_to_slider_frame(self) -> None:
        self.frame_jump_var.set(str(int(round(self.frame_slider_var.get()))))
        self._jump_to_frame()

    def _toggle_play(self) -> None:
        if self.annotation_mode_var.get():
            self.annotation_mode_var.set(False)
            self._toggle_annotation_mode()
        self.playing = not self.playing
        self.play_button.configure(text="暂停" if self.playing else "播放")
        if self.playing:
            self._play_tick()

    def _play_tick(self) -> None:
        if not self.playing:
            return
        self._move_frame(1)
        self.after(self._play_interval_ms(), self._play_tick)

    def _play_interval_ms(self) -> int:
        try:
            speed = float(self.play_speed_var.get().rstrip("x"))
        except (TypeError, ValueError):
            speed = 1.0
        speed = max(0.25, min(4.0, speed))
        return max(20, round(80 / speed))

    def _load_current_frame(self) -> None:
        if not self.files:
            return
        try:
            loaded = load_bmp_gray(self.files[self.current_index])
            self.loaded_gray = self._adapt_loaded_image(loaded.gray)
            self._process_loaded()
            self._render()
            self._update_status(loaded.original_width, loaded.original_height)
        except Exception as exc:
            messagebox.showerror("加载失败", str(exc))

    def _adapt_loaded_image(self, gray: list[list[int]]) -> list[list[int]]:
        """MyCar 将正常图片旋转180°，数组、算法和UI统一使用MCU方向。"""
        width = self.width_var.get()
        height = self.height_var.get()
        if self.algo_index != 1:
            return adapt_image(
                gray, self.adapt_mode_var.get(), width, height)

        mcu_rows = min(height, MyCarLineFitAlgorithm.simulation_height)
        normal_image = adapt_image(gray, "stretch", width, mcu_rows)
        return [row[::-1] for row in normal_image[::-1]]

    def _refresh(self) -> None:
        if not self.files:
            return
        self._load_current_frame()

    def _process_loaded(self) -> None:
        if self.loaded_gray is None:
            return
        self.result = self.algorithm.process(self.loaded_gray, self._params())

    def _params(self) -> AlgorithmParams:
        return AlgorithmParams(
            image_width=self.width_var.get(),
            image_height=self.height_var.get(),
            otsu_block_count=self.block_var.get(),
            edge_search_win=self.search_var.get(),
            center_smooth_win=self.smooth_var.get(),
            outlier_thresh=self.outlier_var.get(),
            forward_weight_near=self.forward_weight_var.get(),
            near_rows=self.near_rows_var.get(),
            line_valid_min_width=self.valid_width_var.get(),
            white_is_road=self.white_is_road_var.get(),
        )

    def _render(self) -> None:
        self.canvas.delete("all")
        self.image_render_rect = None
        if self.loaded_gray is None:
            return
        overlay = self._overlay_points() if self.overlay_var.get() else []
        display_gray = self._display_image(self.loaded_gray)
        display_overlay = [
            (*self._display_point(column, row, len(display_gray[0]), len(display_gray)), color)
            for column, row, color in overlay
        ]
        ppm = gray_to_ppm(display_gray, display_overlay)
        self.photo = tk.PhotoImage(data=ppm, format="PPM")

        src_w = self.photo.width()
        src_h = self.photo.height()
        can_w = max(1, self.canvas.winfo_width())
        can_h = max(1, self.canvas.winfo_height())
        show_legend = self.overlay_var.get() or (
            self.annotation_visible_var.get()
            and (self.annotation_mode_var.get() or self._current_annotation())
        )
        # 图例横向放在顶部；其余区域全部留给图像，避免浪费左右宽度。
        legend_entries = self._legend_entries() if show_legend else []
        legend_columns = max(1, (can_w - 28) // 145)
        legend_rows = (
            (len(legend_entries) + legend_columns - 1) // legend_columns
            if legend_entries else 0
        )
        legend_space = 12 + legend_rows * 28 if legend_rows else 0
        image_area_h = max(src_h, can_h - legend_space)
        scale = max(1, min(can_w // src_w, image_area_h // src_h))
        display = self.photo.zoom(scale, scale)
        self.photo = display
        x = (can_w - src_w * scale) // 2
        y = legend_space + (image_area_h - src_h * scale) // 2
        self.image_render_rect = (x, y, src_w, src_h, scale)
        self.canvas.create_image(x, y, image=self.photo, anchor="nw")
        if self.overlay_var.get() and self.show_cross_turn_points_var.get():
            self._draw_cross_turn_points(x, y, src_w, src_h, scale)
        if self.overlay_var.get() or self.annotation_mode_var.get():
            self._draw_control_boundary(x, y, src_w * scale, src_h, scale)
        if self.annotation_visible_var.get():
            self._draw_annotation(x, y, src_w, src_h, scale)
        if show_legend:
            self._draw_legend()

    def _display_image(self, gray: list[list[int]]) -> list[list[int]]:
        """只转换主界面显示方向，不修改算法使用的 loaded_gray。"""
        if not self.rotate_display_var.get():
            return gray
        return [row[::-1] for row in gray[::-1]]

    def _display_point(
        self, column: int, row: int, width: int, height: int
    ) -> tuple[int, int]:
        """把算法数组坐标转换为当前主界面的显示坐标。"""
        if self.rotate_display_var.get():
            return width - 1 - column, height - 1 - row
        return column, row

    def _draw_control_boundary(
        self, image_x: int, image_y: int, display_width: int, source_height: int, scale: int
    ) -> None:
        near_rows = max(1, min(source_height, self.near_rows_var.get()))

        if self.algo_index == 1:
            # MyCar 的画面本身就是 MCU 的 70 行，不需要额外分割线。
            return

        # 原始算法：控制分界线
        boundary_row = max(0, source_height - near_rows * 2)
        boundary_y = image_y + boundary_row * scale
        x2 = image_x + display_width

        self.canvas.create_line(
            image_x, boundary_y, x2, boundary_y,
            fill="#273740", width=4, dash=(10, 6),
        )
        self.canvas.create_line(
            image_x, boundary_y, x2, boundary_y,
            fill="#f2b72f", width=2, dash=(10, 6),
        )

        label_width = 228
        label_height = 25
        label_right = x2 - 8
        label_bottom = boundary_y - 7
        self.canvas.create_rectangle(
            label_right - label_width,
            label_bottom - label_height,
            label_right,
            label_bottom,
            fill="#fff4d6",
            outline="#c99116",
        )
        self.canvas.create_text(
            label_right - 10,
            label_bottom - label_height // 2,
            text="远端预测区 | 参与预判，不直接控车",
            fill="#6f4c05",
            anchor="e",
            font=("Microsoft YaHei UI", 9, "bold"),
        )

    def _draw_cross_turn_points(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """用实心圆和准星显示差分法找到的拐点。"""
        if self.result is None:
            return
        radius = max(8, scale * 3)
        for column, row, label, _src in self.result.cross_turn_points:
            if not (0 <= column < width and 0 <= row < height):
                continue
            column, row = self._display_point(column, row, width, height)
            x = image_x + column * scale + scale // 2
            y = image_y + row * scale + scale // 2
            color = "#ff7a00" if label.startswith("左") else "#d92cff"

            # 黑色外圈
            self.canvas.create_oval(
                x - radius, y - radius, x + radius, y + radius,
                outline="#101820", width=6,
            )
            self.canvas.create_oval(
                x - radius, y - radius, x + radius, y + radius,
                fill=color, outline=color, width=3,
            )
            # 准星
            self.canvas.create_line(x - radius - 4, y, x + radius + 4, y, fill=color, width=3)
            self.canvas.create_line(x, y - radius - 4, x, y + radius + 4, fill=color, width=3)

            text = label + " (d)"
            text_x = x + radius + 6 if label.startswith("左") else x - radius - 6
            anchor = "w" if label.startswith("左") else "e"
            self.canvas.create_text(
                text_x + 1, y + 1, text=text, fill="#101820", anchor=anchor,
                font=("Microsoft YaHei UI", 10, "bold"),
            )
            self.canvas.create_text(
                text_x, y, text=text, fill=color, anchor=anchor,
                font=("Microsoft YaHei UI", 10, "bold"),
            )

    def _legend_entries(self) -> list[tuple[str, str]]:
        entries = []
        if self.show_left_edge_var.get():
            entries.append(("左边界", "#ff3c3c"))
        if self.show_right_edge_var.get():
            entries.append(("右边界", "#288cff"))
        if self.show_center_line_var.get():
            entries.append(("中线", "#1eff50"))
        if self.result is not None and self.result.longest_white_left_col >= 0:
            if self.show_left_longest_var.get():
                entries.append(("左最长白列", "#ffc000"))
            if self.show_right_longest_var.get():
                entries.append(("右最长白列", "#b050ff"))
        if (self.result is not None and self.result.cross_active
                and self.show_cross_repair_var.get()):
            entries.append(("十字补线", "#00a990"))
        if (self.result is not None and self.result.cross_turn_points
                and self.show_cross_turn_points_var.get()):
            entries.append(("拐点(diff 差分法)", "#ff7a00"))
        # 原始算法才有"控制分界"概念
        if self.algo_index == 0:
            entries.append(("控制分界", "#f2b72f"))
        if self.annotation_visible_var.get() and (
            self.annotation_mode_var.get() or self._current_annotation()
        ):
            entries.append(("人工中线", "#ff4fa3"))
        if (self.result is not None and self.result.scene_name == "crossroad"
                and self.show_road_target_var.get()):
            entries.append(("路口目标", "#00a990"))
        return entries

    def _draw_legend(self) -> None:
        entries = self._legend_entries()
        if not entries:
            return

        x0 = 14
        y0 = 6
        item_w = 145
        row_h = 28
        columns = max(1, (max(1, self.canvas.winfo_width()) - 28) // item_w)
        rows = (len(entries) + columns - 1) // columns
        width = min(columns, len(entries)) * item_w
        height = rows * row_h
        self.canvas.create_rectangle(
            x0,
            y0,
            x0 + width,
            y0 + height,
            fill="#f7faf9",
            outline="#b8c8cb",
        )
        for i, (label, color) in enumerate(entries):
            column = i % columns
            row = i // columns
            item_x = x0 + column * item_w
            y = y0 + row * row_h + row_h // 2
            self.canvas.create_line(item_x + 12, y, item_x + 42, y, fill=color, width=4)
            self.canvas.create_text(
                item_x + 50,
                y,
                text=label,
                fill="#2a3b43",
                anchor="w",
                font=("Microsoft YaHei UI", 10),
            )

    def _draw_annotation(self, image_x: int, image_y: int, width: int, height: int, scale: int) -> None:
        points = self._current_annotation()
        if not points:
            return
        coords: list[int] = []
        for row, column in sorted(points.items()):
            if 0 <= row < height and 0 <= column < width:
                column, row = self._display_point(column, row, width, height)
                coords.extend((image_x + column * scale + scale // 2, image_y + row * scale + scale // 2))
        if len(coords) < 2:
            return
        line_width = max(3, min(6, scale + 1))
        if len(coords) >= 4:
            self.canvas.create_line(*coords, fill="#702246", width=line_width + 2, smooth=False)
            self.canvas.create_line(*coords, fill="#ff4fa3", width=line_width, smooth=False)
        else:
            x, y = coords
            radius = max(3, scale)
            self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill="#ff4fa3", outline="#702246")

    def _toggle_annotation_mode(self) -> None:
        enabled = self.annotation_mode_var.get()
        if enabled and self.playing:
            self.playing = False
            self.play_button.configure(text="播放")
        self.canvas.configure(cursor="crosshair" if enabled else "")
        self._update_annotation_status()
        self._render()

    def _toggle_annotation_visibility(self) -> None:
        self._render()

    def _annotation_press(self, event: tk.Event) -> None:
        if not self.annotation_mode_var.get():
            return
        point = self._canvas_to_image(event.x, event.y)
        if point is None:
            return
        key = self._current_annotation_key()
        if key is None:
            return
        self.annotation_history.setdefault(key, []).append(dict(self.annotations.get(key, {})))
        self.annotation_history[key] = self.annotation_history[key][-30:]
        self.annotation_stroke_active = True
        self.annotation_last_point = point
        self._set_annotation_segment(point, point)

    def _annotation_drag(self, event: tk.Event) -> None:
        if not self.annotation_stroke_active or self.annotation_last_point is None:
            return
        point = self._canvas_to_image(event.x, event.y)
        if point is None:
            return
        self._set_annotation_segment(self.annotation_last_point, point)
        self.annotation_last_point = point

    def _annotation_release(self, _event: tk.Event) -> None:
        if not self.annotation_stroke_active:
            return
        self.annotation_stroke_active = False
        self.annotation_last_point = None
        self._save_annotations()
        self._refresh_annotation_marker()
        self._update_annotation_status()

    def _canvas_to_image(self, canvas_x: int, canvas_y: int) -> tuple[int, int] | None:
        if self.image_render_rect is None:
            return None
        image_x, image_y, width, height, scale = self.image_render_rect
        column = (canvas_x - image_x) // scale
        row = (canvas_y - image_y) // scale
        if column < 0 or column >= width or row < 0 or row >= height:
            return None
        if self.rotate_display_var.get():
            column = width - 1 - column
            row = height - 1 - row
        return int(column), int(row)

    def _set_annotation_segment(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        key = self._current_annotation_key()
        if key is None:
            return
        annotation = self.annotations.setdefault(key, {})
        x0, y0 = start
        x1, y1 = end
        if y0 == y1:
            annotation[y1] = x1
        else:
            first, last = sorted((y0, y1))
            for row in range(first, last + 1):
                ratio = (row - y0) / (y1 - y0)
                annotation[row] = int(round(x0 + (x1 - x0) * ratio))
        self._update_annotation_status()
        self._render()

    def _undo_annotation(self) -> None:
        key = self._current_annotation_key()
        if key is None:
            return
        history = self.annotation_history.get(key, [])
        if not history:
            self.status_var.set("当前帧没有可撤销的标注操作")
            return
        previous = history.pop()
        if previous:
            self.annotations[key] = previous
        else:
            self.annotations.pop(key, None)
        self._save_annotations()
        self._refresh_annotation_marker()
        self._update_annotation_status()
        self._render()

    def _clear_annotation(self) -> None:
        key = self._current_annotation_key()
        if key is None or not self.annotations.get(key):
            return
        self.annotation_history.setdefault(key, []).append(dict(self.annotations[key]))
        self.annotations.pop(key, None)
        self._save_annotations()
        self._refresh_annotation_marker()
        self._update_annotation_status()
        self._render()

    def _copy_previous_annotation(self) -> None:
        key = self._current_annotation_key()
        if key is None or self.current_index <= 0:
            self.status_var.set("当前已经是第一帧，没有上一帧标注可复制")
            return
        previous_key = self._annotation_key(self.files[self.current_index - 1])
        previous = self.annotations.get(previous_key)
        if not previous:
            self.status_var.set("上一帧还没有人工中线标注")
            return
        self.annotation_history.setdefault(key, []).append(dict(self.annotations.get(key, {})))
        self.annotations[key] = dict(previous)
        self._save_annotations()
        self._refresh_annotation_marker()
        self._update_annotation_status()
        self._render()

    def _annotation_key(self, path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    def _current_annotation_key(self) -> str | None:
        if not self.files:
            return None
        return self._annotation_key(self.files[self.current_index])

    def _current_annotation(self) -> dict[int, int]:
        key = self._current_annotation_key()
        return self.annotations.get(key, {}) if key is not None else {}

    @staticmethod
    def _dense_annotation(points: dict[int, int]) -> dict[int, int]:
        if len(points) < 2:
            return dict(points)
        ordered = sorted(points.items())
        dense: dict[int, int] = {}
        for (row0, x0), (row1, x1) in zip(ordered, ordered[1:]):
            span = row1 - row0
            if span <= 0:
                continue
            for row in range(row0, row1):
                ratio = (row - row0) / span
                dense[row] = int(round(x0 + (x1 - x0) * ratio))
        dense[ordered[-1][0]] = ordered[-1][1]
        return dense

    def _update_annotation_status(self) -> None:
        count = len(self._current_annotation())
        if self.annotation_mode_var.get():
            self.annotation_status_var.set(f"全图可绘制 · 已标 {count} 行 · 自动保存")
        elif count:
            self.annotation_status_var.set(f"本帧已有 {count} 行人工标注")
        else:
            self.annotation_status_var.set("开启后在图中按住左键绘制")

    def _refresh_annotation_marker(self) -> None:
        if not self.files or self.current_index >= self.file_list.size():
            return
        path = self.files[self.current_index]
        marker = "[标] " if self.annotations.get(self._annotation_key(path)) else ""
        self.file_list.delete(self.current_index)
        self.file_list.insert(self.current_index, marker + os.path.basename(path))
        self.file_list.selection_set(self.current_index)

    def _load_annotations(self) -> None:
        if not os.path.isfile(ANNOTATION_STORE):
            return
        try:
            with open(ANNOTATION_STORE, "r", encoding="utf-8") as f:
                stored = json.load(f)
            for path, points in stored.get("frames", {}).items():
                self.annotations[self._annotation_key(path)] = {
                    int(row): int(column) for row, column in points.items()
                }
        except (OSError, ValueError, TypeError):
            self.annotations = {}

    def _save_annotations(self) -> None:
        os.makedirs(ANNOTATION_DIR, exist_ok=True)
        payload = {
            "version": 1,
            "frames": {
                path: {str(row): column for row, column in sorted(points.items())}
                for path, points in sorted(self.annotations.items()) if points
            },
        }
        temp_path = ANNOTATION_STORE + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(temp_path, ANNOTATION_STORE)

    def _export_annotations_csv(self) -> None:
        annotated = [(path, points) for path, points in self.annotations.items() if points]
        if not annotated:
            messagebox.showinfo("暂无标注", "请先开启人工标注，在赛道图中绘制理想中线。")
            return
        os.makedirs(ANNOTATION_DIR, exist_ok=True)
        out_path = os.path.join(ANNOTATION_DIR, "centerline_annotations.csv")
        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "frame", "row", "center_x"])
            for path, points in sorted(annotated):
                frame = os.path.splitext(os.path.basename(path))[0]
                for row, column in sorted(self._dense_annotation(points).items()):
                    writer.writerow([path, frame, row, column])
        messagebox.showinfo("标注导出完成", f"已导出 {len(annotated)} 帧人工中线：\n{out_path}")

    def _overlay_points(self) -> list[tuple[int, int, tuple[int, int, int]]]:
        if self.result is None:
            return []
        points: list[tuple[int, int, tuple[int, int, int]]] = []
        center_start = self.result.center_visible_start

        # 十字补线专用颜色（青色）
        CROSS_COLOR = (0, 169, 144)

        has_cross = (self.result.cross_active
                     and self.result.cross_repaired_left
                     and self.result.cross_repaired_right)

        for y in range(self.result.height):
            left = self.result.left_edge[y]
            right = self.result.right_edge[y]
            center = self.result.center_line[y]
            left_visible = (
                not self.result.left_edge_visible
                or (y < len(self.result.left_edge_visible) and self.result.left_edge_visible[y])
            )
            right_visible = (
                not self.result.right_edge_visible
                or (y < len(self.result.right_edge_visible) and self.result.right_edge_visible[y])
            )

            # 十字补线区域用青色，普通区域用红/蓝
            is_left_repaired = (has_cross and y < len(self.result.cross_repaired_left)
                                and self.result.cross_repaired_left[y])
            is_right_repaired = (has_cross and y < len(self.result.cross_repaired_right)
                                 and self.result.cross_repaired_right[y])
            is_center_repaired = (has_cross and y < len(self.result.cross_repaired_center)
                                  and self.result.cross_repaired_center[y])

            show_left = ((is_left_repaired and self.show_cross_repair_var.get())
                         or (not is_left_repaired and self.show_left_edge_var.get()))
            show_right = ((is_right_repaired and self.show_cross_repair_var.get())
                          or (not is_right_repaired and self.show_right_edge_var.get()))
            # 原始无效行隐藏；十字算法生成的补线不受原始可见范围限制。
            if (left_visible or is_left_repaired) and show_left:
                points.append((left, y, CROSS_COLOR if is_left_repaired else (255, 60, 60)))
            if (right_visible or is_right_repaired) and show_right:
                points.append((right, y, CROSS_COLOR if is_right_repaired else (40, 140, 255)))
            if y < center_start:
                continue
            if is_center_repaired:
                if not self.show_cross_repair_var.get():
                    continue
            elif not self.show_center_line_var.get():
                continue
            color = CROSS_COLOR if is_center_repaired else (30, 255, 80)
            points.append((center, y, color))
            if 0 <= center - 1:
                points.append((center - 1, y, color))
            if center + 1 < self.result.width:
                points.append((center + 1, y, color))

        # 最长白列是左右搜线的起始基准，用虚线避免遮挡边界和中线。
        longest_cols = (
            (self.result.longest_white_left_col, (255, 192, 0), self.show_left_longest_var.get()),
            (self.result.longest_white_right_col, (176, 80, 255), self.show_right_longest_var.get()),
        )
        for column, color, enabled in longest_cols:
            if enabled and 0 <= column < self.result.width:
                for y in range(0, self.result.height, 3):
                    points.append((column, y, color))
                    if y + 1 < self.result.height:
                        points.append((column, y + 1, color))
        if (
            self.show_road_target_var.get()
            and
            self.result.scene_name == "crossroad"
            and 0 <= self.result.target_column < self.result.width
            and 0 <= self.result.target_row < self.result.height
        ):
            target_x = self.result.target_column
            target_y = self.result.target_row
            for offset in range(-4, 5):
                points.append((target_x + offset, target_y, (0, 169, 144)))
            for offset in range(-3, 4):
                points.append((target_x, target_y + offset, (0, 169, 144)))
        return points

    def _update_status(self, original_w: int, original_h: int) -> None:
        if self.result is None or not self.files:
            return
        self._update_road_panel()
        path = self.files[self.current_index]
        self.frame_var.set(f"{self.current_index + 1:04d} / {len(self.files):04d} · {os.path.basename(path)}")
        self.frame_position_var.set(f"第 {self.current_index + 1} / {len(self.files)} 张")
        self.frame_jump_var.set(str(self.current_index + 1))
        self.frame_slider_var.set(self.current_index + 1)
        self.deviation_var.set(f"{self.result.deviation:+d} px")
        if self.result.line_valid:
            if self.algo_index == 0:
                self.valid_var.set(
                    "十字路口·直行" if self.result.scene_name == "crossroad" else "识别正常"
                )
            else:
                if self.result.cross_active:
                    self.valid_var.set("十字路口·已补线")
                else:
                    self.valid_var.set("识别正常")
            self.valid_value.configure(bg="#e5f3eb", fg="#287248")
        else:
            self.valid_var.set("识别异常")
            self.valid_value.configure(bg="#f9e7e9", fg="#a13a4b")
        self.mcu_info.configure(text=
            f"MCU: speed={self.mcu_cruise_speed}  k={self.mcu_k_steer}  "
            f"slow={self.mcu_curve_slow}  near_rows={self.mcu_near_rows}"
            f"  |  上位机 near_rows={self.near_rows_var.get()}"
        )
        status_suffix = ""
        if self.result is not None and self.result.cross_active:
            cross_l = sum(self.result.cross_repaired_left) if self.result.cross_repaired_left else 0
            cross_r = sum(self.result.cross_repaired_right) if self.result.cross_repaired_right else 0
            cross_c = sum(self.result.cross_repaired_center) if self.result.cross_repaired_center else 0
            status_suffix = f"  十字补线 L{cross_l} R{cross_r} C{cross_c}"
        self.status_var.set(
            f"原图 {original_w} x {original_h}    工作图 {self.result.width} x {self.result.height}    "
            f"有效行 {self.result.valid_rows}/{self.result.height}    "
            f"中线可见 {self.result.height - self.result.center_visible_start}/{self.result.height}    "
            f"边界可见 左{sum(self.result.left_edge_visible) if self.result.left_edge_visible else self.result.height} "
            f"右{sum(self.result.right_edge_visible) if self.result.right_edge_visible else self.result.height}    "
            f"Otsu {self.result.thresholds}"
            + status_suffix
        )
        self._update_annotation_status()

    def _export_current_csv(self) -> None:
        if self.result is None or not self.files:
            return
        out_dir = os.path.join(APP_DIR, "exports")
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(self.files[self.current_index]))[0]
        out_path = os.path.join(out_dir, f"{base}_line.csv")
        self._write_line_csv(out_path, self.files[self.current_index], self.result)
        messagebox.showinfo("导出完成", out_path)

    def _batch_export_group(self) -> None:
        if not self.files:
            return
        out_dir = os.path.join(APP_DIR, "exports")
        os.makedirs(out_dir, exist_ok=True)
        group_name = os.path.basename(os.path.dirname(self.files[0])) or "group"
        out_path = os.path.join(out_dir, f"{group_name}_summary.csv")
        params = self._params()
        self.algorithm.reset()
        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "deviation", "line_valid", "valid_rows", "center_visible_rows", "thresholds"])
            for path in self.files:
                loaded = load_bmp_gray(path)
                gray = self._adapt_loaded_image(loaded.gray)
                result = self.algorithm.process(gray, params)
                writer.writerow([
                    path,
                    result.deviation,
                    int(result.line_valid),
                    result.valid_rows,
                    result.height - result.center_visible_start,
                    " ".join(map(str, result.thresholds)),
                ])
        self.algorithm.reset()
        self._load_current_frame()
        messagebox.showinfo("批量导出完成", out_path)

    def _write_line_csv(self, out_path: str, image_path: str, result: LineFitResult) -> None:
        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["image", image_path])
            writer.writerow(["deviation", result.deviation])
            writer.writerow(["line_valid", int(result.line_valid)])
            writer.writerow(["thresholds", *result.thresholds])
            writer.writerow([])
            writer.writerow(["row", "left", "right", "center", "left_visible", "right_visible", "center_visible"])
            for row in range(result.height):
                left_visible = not result.left_edge_visible or result.left_edge_visible[row]
                right_visible = not result.right_edge_visible or result.right_edge_visible[row]
                writer.writerow([
                    row,
                    result.left_edge[row],
                    result.right_edge[row],
                    result.center_line[row],
                    int(left_visible),
                    int(right_visible),
                    int(row >= result.center_visible_start),
                ])


if __name__ == "__main__":
    app = HostComputerApp()
    app.mainloop()
