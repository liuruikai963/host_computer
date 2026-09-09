from __future__ import annotations

import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from algorithm_interface import AlgorithmParams, LineFitResult
from algorithms import MyCarLineFitAlgorithm
from image_io import adapt_image, gray_to_ppm, list_bmp_files, list_image_groups, load_bmp_gray
from profile_window import ProfileWindow
from serial_assistant_window import SerialAssistantWindow
from sd_record_window import SDRecordWindow


APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET = os.path.join(APP_DIR, "PVC")


class HostComputerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("智能车赛道识别上位机")
        self.geometry("1360x820")
        self.minsize(1080, 680)
        self.configure(background="#edf0f1")

        self.algorithm = MyCarLineFitAlgorithm()      # 默认使用 MyCar 算法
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
        self.aux_intersections: dict[str, tuple[float, float] | None] = {
            "left": None,
            "right": None,
        }
        self.locked_intersection_side: str | None = None
        self.drag_target: str | None = None          # 当前拖拽的标线: "aim" / "col"
        self.drag_start: tuple[int, int] | None = None

        self._build_vars()
        self._configure_style()
        self._build_ui()
        self._load_groups()

    def _open_sd_record(self) -> None:
        """打开 MCU SD 训练记录的串口接收和逐帧回放窗口。"""
        SDRecordWindow(self)

    def _open_profile_reader(self) -> None:
        """Open the read-only UART3 receiver for MCU SD profile snapshots."""
        ProfileWindow(self)

    def _open_serial_assistant(self) -> None:
        """Open a general UART terminal for MCU connection checks."""
        SerialAssistantWindow(self)

    def _build_vars(self) -> None:
        self.group_var = tk.StringVar()
        self.status_var = tk.StringVar(value="就绪")
        self.cache_state_var = tk.StringVar(value="识别缓存：未生成")   # 未更新/更新中/已更新
        self.frame_cache: dict[int, dict] = {}      # 帧索引 -> 该帧完整 LineFitResult 字典
        self.cache_path: str = ""                    # 当前数据集的缓存文件路径
        self.cache_generating = False
        self._regen_job: str | None = None           # 参数变更后的防抖重建任务
        self.adapt_mode_var = tk.StringVar(value="stretch")
        self.white_is_road_var = tk.BooleanVar(value=True)
        self.show_track_var = tk.BooleanVar(value=True)
        self.overlay_var = tk.BooleanVar(value=True)
        self.rotate_display_var = tk.BooleanVar(value=True)
        self.show_left_edge_var = tk.BooleanVar(value=True)
        self.show_right_edge_var = tk.BooleanVar(value=True)
        self.show_center_line_var = tk.BooleanVar(value=True)
        self.show_left_longest_var = tk.BooleanVar(value=False)
        self.show_right_longest_var = tk.BooleanVar(value=False)
        self.show_cross_repair_var = tk.BooleanVar(value=True)
        self.show_road_target_var = tk.BooleanVar(value=False)
        self.show_cross_turn_points_var = tk.BooleanVar(value=False)
        self.show_regression_aux_left_var = tk.BooleanVar(value=False)
        self.show_regression_aux_right_var = tk.BooleanVar(value=False)
        self.show_aim_row_var = tk.BooleanVar(value=True)   # 偏差行黄色横线显示开关
        self.show_guide_col_var = tk.BooleanVar(value=False) # 参考列黄色竖线显示开关
        self.show_raw_view_var = tk.BooleanVar(value=False)  # 原始视图：十字帧显示补线前边界/中线
        self.show_center_fit_var = tk.BooleanVar(value=False)  # 中线三次多项式拟合曲线
        self.show_s_curve_points_var = tk.BooleanVar(value=False)  # S弯道点标注
        self.show_roundabout_points_var = tk.BooleanVar(value=False)  # 环岛拐点标注

        self.width_var = tk.IntVar(value=188)
        self.height_var = tk.IntVar(value=70)
        self.near_rows_var = tk.IntVar(value=50)
        self.aim_row_var = tk.IntVar(value=33)   # 偏差计算行，与 MCU g_mc_aim_row 一致
        self.guide_col_var = tk.IntVar(value=98) # 参考列列号（小车视角：最左187/最右0）
        # 环岛可调参数
        self.roundabout_lost_threshold_var = tk.IntVar(value=18)
        self.roundabout_bottom_lost_threshold_var = tk.IntVar(value=15)
        self.roundabout_jump_threshold_var = tk.IntVar(value=3)
        self.roundabout_stable_threshold_var = tk.IntVar(value=4)
        self.roundabout_mid_col_dist_var = tk.IntVar(value=40)
        self.roundabout_mid_outward_rows_var = tk.IntVar(value=3)  # 中拐点上下连续向外行数
        self.roundabout_exit_slope_coeff_var = tk.DoubleVar(value=2.0)  # 出环补线斜率系数
        self.frame_var = tk.StringVar(value="等待加载图像")
        self.frame_position_var = tk.StringVar(value="未加载帧")
        self.frame_jump_var = tk.StringVar(value="1")
        self.frame_slider_var = tk.DoubleVar(value=1)
        self.play_speed_var = tk.StringVar(value="1.0x")
        self.deviation_var = tk.StringVar(value="-- px")
        self.road_type_var = tk.StringVar(value="等待识别")
        self.road_nearest_intersection_var = tk.StringVar(value="最近交点：--")
        self.road_intersection_thresholds_var = tk.StringVar(value="弯道≤50 · 减速≤55")
        self.aux_intersection_var = tk.StringVar(value="辅助线交点：--")
        self.s_curve_info_var = tk.StringVar(value="S弯道点：--")
        self.road_curve_intersection_threshold_var = tk.IntVar(value=50)
        self.road_short_intersection_threshold_var = tk.IntVar(value=55)
        self.long_straight_threshold_var = tk.IntVar(value=35)  # 连续直道帧数≥此值 → 长直道
        self.prestart_frames_var = tk.IntVar(value=30)  # 模拟单片机发车等待期帧数，期间直道帧不累计
        self.consecutive_straight_frames = 0                    # 连续直道帧计数（跨帧状态）
        self.frame_straight_count: dict[int, int] = {}          # 每帧处理完后的计数缓存：key=下一帧索引
        self.frame_road_brake: dict[int, str] = {}              # 进入每帧前的减速区保持类型缓存：key=帧索引，'大减速'/'小减速'/None
        self.frame_s_curve: dict[int, bool] = {}                # 每帧是否为S弯道缓存：key=帧索引
        self.frame_roundabout: dict[int, tuple[int, str]] = {}  # 每帧环岛状态缓存：(state, side)
        self.valid_var = tk.StringVar(value="待识别")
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
        header_road = ttk.Frame(header, style="Header.TFrame")
        header_road.grid(row=0, column=1, rowspan=2, sticky="n", padx=20)
        ttk.Label(header_road, text="道路判断", style="HeaderSub.TLabel").grid(
            row=0, column=0, sticky="e", padx=(0, 8)
        )
        self.road_type_value = tk.Label(
            header_road, textvariable=self.road_type_var,
            bg="#e8eff1", fg="#4d6872",
            font=("Microsoft YaHei UI", 17, "bold"), padx=16, pady=6,
        )
        self.road_type_value.grid(row=0, column=1, sticky="w")
        # 弯道/减速区/长直道行数阈值：编辑后点击"确认"立即生效。
        ttk.Label(header_road, text="弯道≤", style="HeaderSub.TLabel").grid(
            row=0, column=2, sticky="e", padx=(16, 4)
        )
        self.curve_threshold_spin = ttk.Spinbox(
            header_road, from_=0, to=70, width=4,
            textvariable=self.road_curve_intersection_threshold_var,
        )
        self.curve_threshold_spin.grid(row=0, column=3, sticky="w")
        ttk.Label(header_road, text="减速≤", style="HeaderSub.TLabel").grid(
            row=0, column=4, sticky="e", padx=(8, 4)
        )
        self.short_threshold_spin = ttk.Spinbox(
            header_road, from_=0, to=70, width=4,
            textvariable=self.road_short_intersection_threshold_var,
        )
        self.short_threshold_spin.grid(row=0, column=5, sticky="w")
        ttk.Label(header_road, text="长直道≥", style="HeaderSub.TLabel").grid(
            row=0, column=6, sticky="e", padx=(8, 4)
        )
        self.long_straight_threshold_spin = ttk.Spinbox(
            header_road, from_=0, to=999, width=5,
            textvariable=self.long_straight_threshold_var,
        )
        self.long_straight_threshold_spin.grid(row=0, column=7, sticky="w")
        ttk.Button(
            header_road, text="确认", style="Nav.TButton",
            command=self._confirm_road_thresholds,
        ).grid(row=0, column=8, sticky="w", padx=(8, 0))
        ttk.Label(header_road, textvariable=self.road_nearest_intersection_var, style="HeaderSub.TLabel").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(2, 0)
        )
        ttk.Label(header_road, textvariable=self.road_intersection_thresholds_var, style="HeaderSub.TLabel").grid(
            row=1, column=2, sticky="w", padx=(12, 0), pady=(2, 0)
        )
        ttk.Label(header_road, textvariable=self.aux_intersection_var, style="HeaderSub.TLabel").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(2, 0)
        )
        ttk.Label(header_road, textvariable=self.s_curve_info_var, style="HeaderSub.TLabel").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(2, 0)
        )
        ttk.Button(header, text="串口助手", command=self._open_serial_assistant).grid(row=0, column=2, rowspan=2, sticky="e", padx=(4, 8))
        ttk.Button(header, text="读取参数槽位", command=self._open_profile_reader).grid(row=0, column=3, rowspan=2, sticky="e", padx=(0, 8))
        ttk.Button(header, text="SD 记录回放", style="Primary.TButton", command=self._open_sd_record).grid(row=0, column=4, rowspan=2, sticky="e", padx=(0, 12))
        ttk.Label(header, text="视觉拟合 · 参数调试 · 数据导出", style="HeaderSub.TLabel").grid(row=1, column=0, sticky="w", pady=(1, 0))
        ttk.Label(header, text="PVC 赛道算法", style="HeaderMeta.TLabel", padding=(10, 4)).grid(row=0, column=5, rowspan=2, sticky="e")

        content = ttk.Frame(self, style="App.TFrame")
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        left_shell = ttk.Frame(content, style="Sidebar.TFrame", width=320)
        left_shell.grid(row=0, column=0, sticky="nsew")
        left_shell.grid_propagate(False)
        left_shell.columnconfigure(0, weight=1)
        left_shell.rowconfigure(0, weight=1)
        self.sidebar_canvas = tk.Canvas(
            left_shell, background="#f7f8f8", highlightthickness=0,
            borderwidth=0, width=302,
        )
        self.sidebar_scrollbar = ttk.Scrollbar(
            left_shell, orient="vertical", command=self.sidebar_canvas.yview,
        )
        self.sidebar_canvas.configure(yscrollcommand=self.sidebar_scrollbar.set)
        self.sidebar_canvas.grid(row=0, column=0, sticky="nsew")
        self.sidebar_scrollbar.grid(row=0, column=1, sticky="ns")
        left = ttk.Frame(self.sidebar_canvas, style="Sidebar.TFrame", padding=(14, 14, 12, 14))
        self.sidebar_window = self.sidebar_canvas.create_window((0, 0), window=left, anchor="nw")
        left.bind("<Configure>", self._sync_sidebar_scrollregion)
        self.sidebar_canvas.bind("<Configure>", self._resize_sidebar_content)
        self.bind_all("<MouseWheel>", self._scroll_sidebar, add="+")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(6, weight=1)

        viewer = ttk.Frame(content, style="Workspace.TFrame", padding=(0, 14, 14, 14))
        viewer.grid(row=0, column=1, sticky="nsew")
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(1, weight=1)

        controls = ttk.LabelFrame(left, text="数据集", padding=10)
        controls.grid(row=0, column=0, sticky="ew")
        ttk.Button(controls, text="打开数据集文件夹", style="Primary.TButton", command=self._choose_dataset).grid(row=0, column=0, sticky="ew")
        self.group_combo = ttk.Combobox(controls, textvariable=self.group_var, state="readonly", width=28)
        self.group_combo.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        controls.columnconfigure(0, weight=1)
        controls.columnconfigure(1, weight=1)
        self.group_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_files_for_group())
        self.generate_cache_button = ttk.Button(controls, text="生成/刷新识别缓存", command=self._generate_cache)
        self.generate_cache_button.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Label(controls, textvariable=self.cache_state_var, style="Muted.TLabel").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(5, 0)
        )
        self.cache_progress = ttk.Progressbar(controls, orient="horizontal", length=260, mode="determinate")
        self.cache_progress.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(2, 6))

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
            options, text="显示赛道", variable=self.show_track_var, command=self._render
        ).grid(row=2, column=0, sticky="w")
        ttk.Checkbutton(
            options, text="显示识别线", variable=self.overlay_var, command=self._render
        ).grid(row=2, column=1, sticky="w")
        ttk.Checkbutton(
            options, text="旋转180°显示", variable=self.rotate_display_var, command=self._render
        ).grid(row=3, column=0, columnspan=2, sticky="w")
        line_options = ttk.Frame(options, style="Sidebar.TFrame", padding=(0, 6, 0, 2))
        line_options.grid(row=4, column=0, columnspan=2, sticky="ew")
        line_groups = (
            ("边界", ("左边界", self.show_left_edge_var), ("右边界", self.show_right_edge_var)),
            ("路径", ("中线", self.show_center_line_var), ("十字补线", self.show_cross_repair_var)),
            ("最长白列", ("左侧", self.show_left_longest_var), ("右侧", self.show_right_longest_var)),
            ("辅助", ("路口目标", self.show_road_target_var), ("十字拐点", self.show_cross_turn_points_var)),
            ("拟合", ("辅助左", self.show_regression_aux_left_var), ("中线曲线", self.show_center_fit_var)),
            ("拟合", ("辅助右", self.show_regression_aux_right_var), ("S弯道点", self.show_s_curve_points_var)),
            ("标线", ("偏差行", self.show_aim_row_var), ("参考列", self.show_guide_col_var)),
            ("标注", ("环岛拐点", self.show_roundabout_points_var), None),
            ("视图", ("原始", self.show_raw_view_var), None),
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
        ttk.Label(options, text="算法", style="Muted.TLabel").grid(row=5, column=0, sticky="w", pady=(8, 0))
        self.algo_combo = ttk.Combobox(
            options, textvariable=self.algorithm_var,
            values=("MyCar算法",),
            state="readonly", width=18,
        )
        self.algo_combo.grid(row=5, column=1, sticky="ew", pady=(8, 0))
        self.algo_combo.current(0)
        self.algo_combo.bind("<<ComboboxSelected>>", lambda _e: self._switch_algorithm())
        options.columnconfigure(1, weight=1)

        params = ttk.LabelFrame(left, text="MyCar 参数", padding=10)
        params.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self._spin(params, "宽度", self.width_var, 40, 400, 0)
        self._spin(params, "工作高度", self.height_var, 30, 70, 1)
        self._spin(params, "近处行数", self.near_rows_var, 1, 70, 2)
        self._spin(params, "偏差行", self.aim_row_var, 1, 70, 3)
        # 参考列只影响竖线显示位置，重绘即可，无需重算帧。
        ttk.Label(params, text="参考列", style="Muted.TLabel").grid(row=4, column=0, sticky="w")
        guide_spin = ttk.Spinbox(params, from_=0, to=187, textvariable=self.guide_col_var, width=8, command=self._render)
        guide_spin.grid(row=4, column=1, sticky="ew")
        guide_spin.bind("<Return>", lambda _e: self._render())
        guide_spin.bind("<FocusOut>", lambda _e: self._render())
        params.columnconfigure(1, weight=1)

        roundabout_params = ttk.LabelFrame(left, text="环岛参数", padding=10)
        roundabout_params.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self._roundabout_spin(roundabout_params, "前置丢线阈值", self.roundabout_lost_threshold_var, 5, 50, 0)
        self._roundabout_spin(roundabout_params, "底部丢线阈值", self.roundabout_bottom_lost_threshold_var, 5, 50, 1)
        self._roundabout_spin(roundabout_params, "跳变阈值", self.roundabout_jump_threshold_var, 1, 20, 2)
        self._roundabout_spin(roundabout_params, "稳定阈值", self.roundabout_stable_threshold_var, 1, 20, 3)
        self._roundabout_spin(roundabout_params, "中上列距", self.roundabout_mid_col_dist_var, 10, 80, 4)
        self._roundabout_spin(roundabout_params, "中拐向外行", self.roundabout_mid_outward_rows_var, 1, 6, 5)
        self._roundabout_spin(roundabout_params, "出环斜率系数", self.roundabout_exit_slope_coeff_var, 0.2, 3.0, 6, 0.1)
        roundabout_params.columnconfigure(1, weight=1)

        actions = ttk.LabelFrame(left, text="导出", padding=10)
        actions.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(actions, text="导出当前帧 CSV", command=self._export_current_csv).grid(row=0, column=0, sticky="ew")
        ttk.Button(actions, text="批量导出当前组", command=self._batch_export_group).grid(row=1, column=0, sticky="ew", pady=(6, 0))
        actions.columnconfigure(0, weight=1)

        ttk.Label(left, text="帧列表", style="Section.TLabel").grid(row=5, column=0, sticky="w", pady=(14, 5))
        self.file_list = tk.Listbox(left, borderwidth=0, highlightthickness=1, highlightbackground="#d1dcdf", highlightcolor="#167d89", background="#fcfdfd", foreground="#40535c", selectbackground="#d8eef0", selectforeground="#214954", activestyle="none", font=("Consolas", 10), exportselection=False)
        self.file_list.grid(row=6, column=0, sticky="nsew")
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
        self.valid_value.grid(row=0, column=3, padx=(5, 12))
        # 方差显示（与偏差/状态并排，颜色与左右边界一致）
        ttk.Label(metrics, text="左方差", style="Muted.TLabel").grid(row=0, column=4, sticky="e")
        self.fangcha_left_label = tk.Label(metrics, text="", fg="#ff3c3c", bg="#e8eff1", font=("Consolas", 10, "bold"), padx=6, pady=3)
        self.fangcha_left_label.grid(row=0, column=5, padx=(4, 12))
        ttk.Label(metrics, text="右方差", style="Muted.TLabel").grid(row=0, column=6, sticky="e")
        self.fangcha_right_label = tk.Label(metrics, text="", fg="#288cff", bg="#e8eff1", font=("Consolas", 10, "bold"), padx=6, pady=3)
        self.fangcha_right_label.grid(row=0, column=7, padx=(4, 12))
        ttk.Label(metrics, text="左丢线", style="Muted.TLabel").grid(row=0, column=8, sticky="e")
        self.lost_left_label = tk.Label(metrics, text="", fg="#ff3c3c", bg="#e8eff1", font=("Consolas", 10, "bold"), padx=6, pady=3)
        self.lost_left_label.grid(row=0, column=9, padx=(4, 12))
        ttk.Label(metrics, text="右丢线", style="Muted.TLabel").grid(row=0, column=10, sticky="e")
        self.lost_right_label = tk.Label(metrics, text="", fg="#288cff", bg="#e8eff1", font=("Consolas", 10, "bold"), padx=6, pady=3)
        self.lost_right_label.grid(row=0, column=11, padx=(4, 0))

        self.canvas = tk.Canvas(viewer, background="#202a30", highlightthickness=1, highlightbackground="#cbd7da", highlightcolor="#167d89")
        self.canvas.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.canvas.bind("<Configure>", lambda _e: self._render())
        # 偏差行/参考列标线：鼠标悬停、拖拽定位
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.info = ttk.Label(viewer, textvariable=self.status_var, style="Muted.TLabel", anchor="w")
        self.info.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.mcu_info = ttk.Label(viewer, style="Muted.TLabel", anchor="w")
        self.mcu_info.grid(row=3, column=0, sticky="ew", pady=(2, 4))

    def _sync_sidebar_scrollregion(self, _event: tk.Event | None = None) -> None:
        self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

    def _resize_sidebar_content(self, event: tk.Event) -> None:
        self.sidebar_canvas.itemconfigure(self.sidebar_window, width=event.width)

    def _scroll_sidebar(self, event: tk.Event) -> str | None:
        if not hasattr(self, "sidebar_canvas"):
            return None
        x0 = self.sidebar_canvas.winfo_rootx()
        y0 = self.sidebar_canvas.winfo_rooty()
        x1 = x0 + self.sidebar_canvas.winfo_width()
        y1 = y0 + self.sidebar_canvas.winfo_height()
        if x0 <= event.x_root < x1 and y0 <= event.y_root < y1:
            delta = -1 if event.delta > 0 else 1
            self.sidebar_canvas.yview_scroll(delta * 3, "units")
            return "break"
        return None

    def _spin(self, parent: ttk.Frame, label: str, var: tk.Variable, frm: int, to: int, row: int) -> None:
        ttk.Label(parent, text=label, style="Muted.TLabel").grid(row=row, column=0, sticky="w")
        spin = ttk.Spinbox(parent, from_=frm, to=to, textvariable=var, width=8, command=self._refresh)
        spin.grid(row=row, column=1, sticky="ew")
        spin.bind("<Return>", lambda _e: self._refresh())
        spin.bind("<FocusOut>", lambda _e: self._refresh())

    def _roundabout_spin(self, parent: ttk.Frame, label: str, var: tk.Variable, frm, to, row: int, increment: float = 1) -> None:
        ttk.Label(parent, text=label, style="Muted.TLabel").grid(row=row, column=0, sticky="w")
        spin = ttk.Spinbox(parent, from_=frm, to=to, increment=increment, textvariable=var, width=8, command=self._refresh)
        spin.grid(row=row, column=1, sticky="ew", padx=(8, 0))
        spin.bind("<Return>", lambda _e: self._refresh())
        spin.bind("<FocusOut>", lambda _e: self._refresh())

    def _confirm_road_thresholds(self) -> None:
        """点击"确认"后立即按新阈值刷新道路判断显示。"""
        self._update_road_panel()
        self.status_var.set(
            f"弯道阈值={self.road_curve_intersection_threshold_var.get()} · "
            f"减速阈值={self.road_short_intersection_threshold_var.get()} · "
            f"长直道阈值={self.long_straight_threshold_var.get()} 已生效"
        )

    def _update_intersection_lock(self) -> None:
        """锁定最先出现交点的一侧，直到该侧交点消失才允许切换。"""
        left = self.aux_intersections["left"]
        right = self.aux_intersections["right"]
        if self.locked_intersection_side == "left" and left is not None:
            return
        if self.locked_intersection_side == "right" and right is not None:
            return

        # 原锁定侧已消失：有另一侧就立即切换；两侧都无则解除锁定。
        if left is None and right is None:
            self.locked_intersection_side = None
        elif left is None:
            self.locked_intersection_side = "right"
        elif right is None:
            self.locked_intersection_side = "left"
        else:
            # 无锁定且两侧同帧出现时，用更靠近小车的一侧作为首次锁定侧。
            self.locked_intersection_side = "left" if left[1] <= right[1] else "right"

    def _update_road_panel(self) -> None:
        if self.result is None:
            self.road_type_var.set("等待识别")
            self.road_nearest_intersection_var.set("最近交点：--")
            self.road_type_value.configure(bg="#e8eff1", fg="#4d6872")
            self.fangcha_left_label.config(text="")
            self.fangcha_right_label.config(text="")
            self.lost_left_label.config(text="")
            self.lost_right_label.config(text="")
            return

        curve_threshold = self.road_curve_intersection_threshold_var.get()
        short_threshold = self.road_short_intersection_threshold_var.get()
        self.road_intersection_thresholds_var.set(
            f"弯道≤{curve_threshold} · 减速≤{short_threshold}"
        )
        if curve_threshold < 0 or short_threshold <= curve_threshold:
            self.road_type_var.set("阈值设置错误")
            self.road_nearest_intersection_var.set("最近交点：--")
            self.road_type_value.configure(bg="#f9ead9", fg="#a15a16")
            self.fangcha_left_label.config(text="")
            self.fangcha_right_label.config(text="")
            self.lost_left_label.config(text="")
            self.lost_right_label.config(text="")
            return

        active_point = self.aux_intersections.get(self.locked_intersection_side)
        if active_point is None:
            self.road_nearest_intersection_var.set("最近交点：无")
            base = "直道"
        else:
            active_row = active_point[1]
            active_name = "左侧" if self.locked_intersection_side == "left" else "右侧"
            self.road_nearest_intersection_var.set(f"锁定{active_name}：{active_row:.1f} 行")
            if active_row <= curve_threshold:
                base = "弯道"
            elif active_row <= short_threshold:
                base = "减速区"   # 原"短直道"判定区，现按前驱状态拆为 大减速/小减速
            else:
                base = "直道"
        # 状态命名：
        #   直道 → 按连续帧数拆为 短直道(<阈值) / 长直道(≥阈值)，均用直道参数
        #   减速区 → 按进入本帧前的连续直道帧数拆为 小减速(<阈值) / 大减速(≥阈值，前驱长直道)
        # 回退/重看帧时先从缓存恢复"进入该帧前的计数"，保证历史帧显示与首次前进完全一致。
        if self.current_index in self.frame_straight_count:
            self.consecutive_straight_frames = self.frame_straight_count[self.current_index]
        prev_straight_count = self.consecutive_straight_frames
        # 减速区保持：本帧处于减速区时，类型由"进入减速区时的前驱状态"决定并全程保持：
        #   进入前是长直道    → 大减速（保持到离开减速区）
        #   进入前是短直道    → 小减速（保持到离开减速区）
        #   上一帧已在减速区  → 保持进入时定的类型
        prev_brake_type = self.frame_road_brake.get(self.current_index)
        long_threshold = self.long_straight_threshold_var.get()
        # 模拟单片机发车等待期：前 N 帧直道不累计（与 MCU g_prestart_ticks 冻结逻辑一致）
        prestart = self.current_index < self.prestart_frames_var.get()

        brake_keep = None
        if base == "弯道":
            road_type, bg, fg = "弯道", "#f8e4e8", "#a13a4b"
            self.consecutive_straight_frames = 0
        elif base == "减速区":
            if prev_brake_type == "大减速":
                road_type, bg, fg = "大减速", "#f9dcae", "#8a5a0d"
                brake_keep = "大减速"
            elif prev_brake_type == "小减速":
                road_type, bg, fg = "小减速", "#fff1d6", "#95611b"
                brake_keep = "小减速"
            elif long_threshold > 0 and prev_straight_count >= long_threshold:
                road_type, bg, fg = "大减速", "#f9dcae", "#8a5a0d"
                brake_keep = "大减速"
            else:
                road_type, bg, fg = "小减速", "#fff1d6", "#95611b"
                brake_keep = "小减速"
            self.consecutive_straight_frames = 0
        else:
            if not prestart:
                self.consecutive_straight_frames += 1
            if long_threshold > 0 and self.consecutive_straight_frames >= long_threshold:
                road_type, bg, fg = "长直道", "#d9ecf7", "#1f6f9e"
            else:
                road_type, bg, fg = "短直道", "#e5f3eb", "#287248"
        # S 弯道检测：S弯道点 ≥ 2 且非十字补线 → 覆盖为"S弯道"，紫色显示，不降速
        s_points = self._detect_s_curve_points(
            self.result.center_line,
            self.result.center_visible_start,
            self.result.height,
        )
        split_detected = self._check_center_split(
            self.result.center_line,
            self.result.center_visible_start,
            self.result.height,
        )
        # 无断裂判断时原本应该判S弯道吗？（后续用于断裂废除显示）
        is_s_original = len(s_points) >= 2 and not self.result.cross_active
        is_s_curve = False
        forced = False   # True=本帧为强制纠正（不计入S历史，强制只使用一次）
        forced_suffix = ""
        s_abandoned_suffix = ""   # 断裂废除S弯道的显示后缀
        # 正常S弯道：无断裂才生效
        if is_s_original and not split_detected:
            is_s_curve = True
            road_type, bg, fg = "S弯道", "#ede6f8", "#5a3aa1"
            self.consecutive_straight_frames = 0
            brake_keep = None
        # 断裂废除：原本是S弯道但有断裂 → 不切S，保留原道路类型，追加提示
        elif is_s_original and split_detected:
            s_abandoned_suffix = "（原应S弯道·中线断裂废除）"
        # 强制S弯道：不受断裂影响，照常生效
        if not is_s_curve:
            if (road_type in ("小减速", "大减速")
                  and not self.result.cross_active):
                # 防误判：连续两个S弯道之后出现减速区 → 强制判为S弯道
                prev1_s = self.frame_s_curve.get(self.current_index - 1, False)
                prev2_s = self.frame_s_curve.get(self.current_index - 2, False)
                if prev1_s and prev2_s:
                    road_type, bg, fg = "S弯道", "#ede6f8", "#5a3aa1"
                    forced_suffix = "（误判·强制S弯道）"
                    is_s_curve = True
                    forced = True
                    self.consecutive_straight_frames = 0
                    brake_keep = None
            elif (self.result.cross_active
                  and self.frame_s_curve.get(self.current_index - 1, False)
                  and self.frame_s_curve.get(self.current_index - 2, False)):
                # 防误判：连续两个S弯道之后出现十字补线 → 强制判为S弯道（与减速区误判同理）
                road_type, bg, fg = "S弯道", "#ede6f8", "#5a3aa1"
                forced_suffix = "（误判·强制S弯道）"
                is_s_curve = True
                forced = True
                self.consecutive_straight_frames = 0
                brake_keep = None
        # 缓存处理完本帧后的计数，作为下一帧（current_index+1）进入时的状态。
        self.frame_straight_count[self.current_index + 1] = self.consecutive_straight_frames
        self.frame_road_brake[self.current_index + 1] = brake_keep
        # 强制纠正的帧不计入S历史：强制只使用一次，避免连锁强制
        self.frame_s_curve[self.current_index] = is_s_curve and not forced
        if self.result.cross_active:
            road_type += " · 十字补线"
        diag = getattr(self.result, "diag_cross", "")
        invalid = getattr(self.result, "diag_cross_invalid", "")
        zone = {"near": "近半场", "far": "远半场"}.get(
            getattr(self.result, "diag_cross_zone", ""), "")
        diag_suffix = f"·{zone}" if zone else ""
        if diag == "left":
            if invalid:
                # 斜入十字不成功：保持回退后的普通道路显示，不提示失败原因。
                # 原显示逻辑：road_type, bg, fg = (
                #     f"左斜入无效({invalid})·回退普通十字", "#f9ead9", "#a15a16")
                pass
            else:
                road_type, bg, fg = f"左斜入十字{diag_suffix}", "#fbe4ef", "#b23a6f"
        elif diag == "right":
            if invalid:
                # 斜入十字不成功：保持回退后的普通道路显示，不提示失败原因。
                # 原显示逻辑：road_type, bg, fg = (
                #     f"右斜入无效({invalid})·回退普通十字", "#f9ead9", "#a15a16")
                pass
            else:
                road_type, bg, fg = f"右斜入十字{diag_suffix}", "#e6e0f8", "#5a3aa1"
        road_type += forced_suffix
        if s_abandoned_suffix:
            road_type += s_abandoned_suffix
        # ===== 环岛显示：最高优先级，覆盖所有其他道路类型 =====
        if hasattr(self.result, "roundabout_active") and self.result.roundabout_active:
            hd_state = self.result.roundabout_state
            hd_side = self.result.roundabout_side
            state_labels = {
                1: "直道接入", 2: "弯道接入", 3: "拉线入环",
                4: "环岛转弯", 5: "拉线出环", 6: "直道摆正", 7: "拉线直行",
            }
            state_label = state_labels.get(hd_state, f"状态{hd_state}")
            side_label = "左环岛" if hd_side == "left" else "右环岛" if hd_side == "right" else "环岛"
            road_type = f"{side_label}·{state_label}"
            if hd_state == 3:
                # 状态3附加A B条件满足情况："●"=命中 / "○"=未命中
                bits = getattr(self.result, "state3_cond_bits", "")
                if bits:
                    marks = "".join(
                        "●" if b == "1" else "○" for b in bits)
                    road_type += f"  [{marks}]  A B"
            bg = "#d6eaf8"   # 浅蓝背景
            fg = "#1a5276"   # 深蓝文字
        # ===== 方差和丢线行数显示（颜色与左右边界一致） =====
        _lf = getattr(self.result, "left_fangcha", 0)
        _rf = getattr(self.result, "right_fangcha", 0)
        _ll = getattr(self.result, "left_lost_rows", 0)
        _rl = getattr(self.result, "right_lost_rows", 0)
        self.fangcha_left_label.config(text=f"{_lf}")
        self.fangcha_right_label.config(text=f"{_rf}")
        self.lost_left_label.config(text=f"{_ll}")
        self.lost_right_label.config(text=f"{_rl}")
        # 缓存环岛状态
        self.frame_roundabout[self.current_index] = (
            getattr(self.result, "roundabout_state", 0),
            getattr(self.result, "roundabout_side", ""),
        )
        # ===== 环岛显示结束 =====
        self.road_type_var.set(road_type)
        self.road_type_value.configure(bg=bg, fg=fg)

    def _update_aux_intersection_info(self) -> None:
        """显示左右辅助线交点及其先后方向；道路类型由最近交点行号决定。"""
        left = self.aux_intersections["left"]
        right = self.aux_intersections["right"]
        left_text = "--" if left is None else f"{left[1]:.1f}"
        right_text = "--" if right is None else f"{right[1]:.1f}"
        if self.locked_intersection_side is None:
            summary = "无交点"
        elif self.locked_intersection_side == "left":
            summary = "右转（锁定左侧）"
        else:
            summary = "左转（锁定右侧）"
        self.aux_intersection_var.set(
            f"辅助线交点：左 {left_text}  右 {right_text}  · {summary}"
        )
        diag = getattr(self.result, "diag_cross", "") if self.result is not None else ""
        if diag:
            label = "左斜入" if diag == "left" else "右斜入"
            zone = {"near": "近半场", "far": "远半场"}.get(
                getattr(self.result, "diag_cross_zone", ""), "")
            if zone:
                label += f"·{zone}"
            corner_row = getattr(self.result, "diag_corner_row", -1)
            if corner_row > 0:
                label += f" 拐点第{corner_row}行"
            # 斜入不成功原因不再提示（原逻辑：invalid → label += f" 无效({invalid})"）
            self.aux_intersection_var.set(
                f"{self.aux_intersection_var.get()}  · {label}"
            )
        # S 弯道点检测信息
        if self.result is not None:
            points = self._detect_s_curve_points(
                self.result.center_line,
                self.result.center_visible_start,
                self.result.height,
            )
            split_detected = self._check_center_split(
                self.result.center_line,
                self.result.center_visible_start,
                self.result.height,
            )
            is_s_original = len(points) >= 2 and not self.result.cross_active
            if is_s_original and split_detected:
                rows = " ".join(f"第{r}行" for r, _ in points)
                self.s_curve_info_var.set(
                    f"S弯道点：{len(points)}（原应S弯道·中线断裂废除）· {rows}"
                )
            else:
                count = len(points)
                if count == 0:
                    self.s_curve_info_var.set("S弯道点：0（直道/单弯）")
                else:
                    rows = " ".join(f"第{r}行" for r, _ in points)
                    label = "S弯道" if count >= 2 else "单弯"
                    self.s_curve_info_var.set(f"S弯道点：{count}（{label}）· {rows}")
        else:
            self.s_curve_info_var.set("S弯道点：--")

    def _switch_algorithm(self) -> None:
        """MyCar is the only retained algorithm; reset it for the current frame."""
        self.algo_index = 1
        self.algorithm = MyCarLineFitAlgorithm()
        self.algorithm.reset()
        self._reset_intersection_lock()
        self._reset_straight_counter()
        self._load_current_frame()

    def _reset_intersection_lock(self) -> None:
        self.locked_intersection_side = None

    def _reset_straight_counter(self) -> None:
        """切换数据集/算法或大跨度跳帧时，清零连续直道计数与逐帧缓存。"""
        self.consecutive_straight_frames = 0
        self.frame_straight_count.clear()
        self.frame_road_brake.clear()
        self.frame_s_curve.clear()
        self.frame_roundabout.clear()

    def _cache_path_for_files(self) -> str:
        if not self.files:
            return ""
        return os.path.join(os.path.dirname(self.files[0]), "_frame_cache.json")

    def _result_to_dict(self) -> dict:
        return json.loads(json.dumps(vars(self.result)))

    def _cache_params_snapshot(self) -> dict:
        """影响识别结果的全部参数快照，用于判断缓存是否过期。"""
        return {
            "width": self.width_var.get(),
            "height": self.height_var.get(),
            "near_rows": self.near_rows_var.get(),
            "aim_row": self.aim_row_var.get(),
            "white_is_road": self.white_is_road_var.get(),
            "roundabout_lost": self.roundabout_lost_threshold_var.get(),
            "roundabout_bottom_lost": self.roundabout_bottom_lost_threshold_var.get(),
            "jump": self.roundabout_jump_threshold_var.get(),
            "stable": self.roundabout_stable_threshold_var.get(),
            "mid_col_dist": self.roundabout_mid_col_dist_var.get(),
            "mid_outward": self.roundabout_mid_outward_rows_var.get(),
            "exit_slope": self.roundabout_exit_slope_coeff_var.get(),
            "prestart_frames": self.prestart_frames_var.get(),
        }

    def _apply_cached_result(self, entry: dict) -> None:
        """恢复该帧完整结果 + 顺序显示状态，保证任意顺序查看显示一致。"""
        self.result = LineFitResult(**entry["result"])
        self.locked_intersection_side = entry.get("locked_side")
        idx = self.current_index
        # 直道计数：进入本帧前的计数 + 处理完后的计数
        self.consecutive_straight_frames = entry.get("straight_before", 0)
        self.frame_straight_count[idx] = self.consecutive_straight_frames
        self.frame_straight_count[idx + 1] = entry.get("straight_after", 0)
        # 减速保持类型（本帧前驱 + 本帧结果）
        if "brake_cur" in entry:
            self.frame_road_brake[idx] = entry.get("brake_cur")
        if "brake_next" in entry:
            self.frame_road_brake[idx + 1] = entry.get("brake_next")
        # S 弯道历史（本帧 + 前两帧），供强制纠正判定
        self.frame_s_curve[idx] = entry.get("s_curve", False)
        self.frame_s_curve[idx - 1] = entry.get("s_prev1", False)
        self.frame_s_curve[idx - 2] = entry.get("s_prev2", False)
        self.aux_intersections = self._find_aux_intersections()

    def _generate_cache(self) -> None:
        """同步顺序跑完当前数据集全部帧，固化每帧完整结果与顺序显示状态。"""
        if not self.files:
            return
        resume_index = self.current_index
        self.algorithm.reset()         # 正放状态机从状态0开始
        self._reset_intersection_lock()
        self._reset_straight_counter()
        self.cache_generating = True
        self.cache_progress.configure(maximum=max(1, len(self.files)), value=0)
        self.cache_state_var.set(f"识别缓存：更新中 0/{len(self.files)}")
        self.generate_cache_button.configure(state="disabled")
        self.play_button.configure(state="disabled")
        cache = {}
        failed = 0
        try:
            for idx, path in enumerate(self.files):
                self.current_index = idx
                try:
                    loaded = load_bmp_gray(path)
                    self.loaded_gray = self._adapt_loaded_image(loaded.gray)
                    self._process_loaded()   # 算法正放 + 交点锁定状态推进
                    # 捕获道路面板顺序状态（进入本帧前）
                    straight_before = self.frame_straight_count.get(
                        idx, self.consecutive_straight_frames)
                    brake_cur = self.frame_road_brake.get(idx)
                    s_prev1 = self.frame_s_curve.get(idx - 1, False)
                    s_prev2 = self.frame_s_curve.get(idx - 2, False)
                    self._update_road_panel()   # 推进直道计数/减速保持/S历史
                    cache[idx] = {
                        "result": self._result_to_dict(),
                        "locked_side": self.locked_intersection_side,
                        "straight_before": straight_before,
                        "straight_after": self.consecutive_straight_frames,
                        "brake_cur": brake_cur,
                        "brake_next": self.frame_road_brake.get(idx + 1),
                        "s_curve": self.frame_s_curve.get(idx, False),
                        "s_prev1": s_prev1,
                        "s_prev2": s_prev2,
                    }
                except Exception:
                    failed += 1   # 单帧失败不中断整体生成，该帧回放时实时计算
                self.cache_progress.configure(value=idx + 1)
                self.cache_state_var.set(
                    f"识别缓存：更新中 {idx + 1}/{len(self.files)}")
                self.update_idletasks()
            self.cache_path = self._cache_path_for_files()
            payload = {
                "version": 12,
                "created": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "params": self._cache_params_snapshot(),
                "frames": {str(k): v for k, v in cache.items()},
            }
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            self.frame_cache = cache
            if failed:
                self.cache_state_var.set(
                    f"识别缓存：已生成 {len(cache)}/{len(self.files)} 帧（{failed} 帧失败）")
            else:
                self.cache_state_var.set(f"识别缓存：已生成 {len(cache)} 帧")
        except Exception as exc:
            self.cache_state_var.set(f"识别缓存：生成失败 {exc}")
        finally:
            self.cache_generating = False
            self.cache_progress.configure(value=len(self.files))
            self.generate_cache_button.configure(state="normal")
            self.play_button.configure(state="normal")
            if self.files:
                self.current_index = max(0, min(resume_index, len(self.files) - 1))
                self.file_list.selection_clear(0, tk.END)
                self.file_list.selection_set(self.current_index)
                self.file_list.see(self.current_index)
                self._load_current_frame()

    def _load_cache_for_group(self) -> None:
        """打开数据集时：缓存有效（版本/参数/帧数一致）则加载，否则自动重建。"""
        self.frame_cache = {}
        self.cache_path = ""
        if not self.files:
            self.cache_state_var.set("识别缓存：未生成")
            return
        self.cache_path = self._cache_path_for_files()
        valid = False
        if os.path.isfile(self.cache_path):
            try:
                with open(self.cache_path, encoding="utf-8") as f:
                    payload = json.load(f)
                frames = payload.get("frames", {})
                if (payload.get("version") == 12
                        and len(frames) == len(self.files)
                        and payload.get("params") == self._cache_params_snapshot()):
                    self.frame_cache = {int(k): v for k, v in frames.items()}
                    self.cache_state_var.set(f"识别缓存：已加载 {len(self.frame_cache)} 帧")
                    valid = True
            except Exception:
                pass
        if not valid:
            if os.path.isfile(self.cache_path):
                self.cache_state_var.set("识别缓存：已过期，正在重建…")
            else:
                self.cache_state_var.set("识别缓存：未生成，正在生成…")
            self._generate_cache()
        else:
            # 缓存有效：立即刷新到新数据集第 0 帧（生成分支已在 finally 里刷新）
            self._load_current_frame()

    def _schedule_cache_regen(self) -> None:
        """参数变更后防抖自动重建缓存，保证显示与当前参数一致。"""
        if not self.files:
            return
        if self._regen_job is not None:
            self.after_cancel(self._regen_job)
        self._regen_job = self.after(1000, self._auto_regen_cache)

    def _auto_regen_cache(self) -> None:
        self._regen_job = None
        if self.cache_generating or not self.files:
            return
        if self.playing:   # 重建期间禁止播放，先暂停
            self.playing = False
            self.play_button.configure(text="播放")
        self.cache_state_var.set("识别缓存：参数已变更，正在重建…")
        self._generate_cache()

    def _choose_dataset(self) -> None:
        folder = filedialog.askdirectory(initialdir=self.dataset_root, title="选择 PVC 数据集文件夹")
        if folder:
            self.dataset_root = folder
            self._load_groups()

    def _load_groups(self) -> None:
        self.groups = list_image_groups(self.dataset_root)
        if not self.groups and os.path.isdir(self.dataset_root):
            self.groups = [self.dataset_root]
        # 环岛文件夹排到最前面，方便打开时默认显示环岛图片
        import re
        def _group_sort_key(g: str) -> tuple:
            base = os.path.basename(g)
            is_roundabout = "环岛" in base
            nat = [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", base)]
            return (0 if is_roundabout else 1, nat)
        self.groups.sort(key=_group_sort_key)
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

    def _clear_view(self) -> None:
        """切换/打开数据集时清空右侧画面与状态，避免残留上一数据集。"""
        self.canvas.delete("all")
        self.image_render_rect = None
        self.result = None
        self.aux_intersections = {"left": None, "right": None}
        self.locked_intersection_side = None
        self.playing = False
        self.play_button.configure(text="播放")
        self.road_type_var.set("等待识别")
        self.road_nearest_intersection_var.set("最近交点：--")
        self.frame_var.set("-- / -- · 未加载")
        self.frame_position_var.set("第 -- / -- 张")

    def _load_files_for_group(self) -> None:
        idx = self.group_combo.current()
        if idx < 0 or idx >= len(self.groups):
            return
        self._clear_view()
        self.files = list_bmp_files(self.groups[idx])
        self.algorithm.reset()
        self._reset_intersection_lock()
        self._reset_straight_counter()   # 新数据集重新累积连续直道帧数
        self.current_index = 0
        self.frame_jump_spin.configure(to=max(1, len(self.files)))
        self.frame_slider.configure(to=max(1, len(self.files)))
        self.frame_jump_var.set("1")
        self.frame_slider_var.set(1)
        self.file_list.delete(0, tk.END)
        for path in self.files:
            self.file_list.insert(tk.END, os.path.basename(path))
        if self.files:
            self.file_list.selection_set(0)
            self._load_cache_for_group()   # 打开即生成/加载识别缓存，播放只读缓存

    def _on_file_selected(self, _event: tk.Event) -> None:
        if self.cache_generating:
            return
        selection = self.file_list.curselection()
        if selection:
            target = int(selection[0])
            if abs(target - self.current_index) > 1:
                self.algorithm.reset()
                self._reset_intersection_lock()
                self._reset_straight_counter()
            elif target <= self.current_index:
                self._reset_intersection_lock()
            self.current_index = target
            self._load_current_frame()

    def _move_frame(self, delta: int) -> None:
        if not self.files or self.cache_generating:
            return
        target = (self.current_index + delta) % len(self.files)
        if abs(target - self.current_index) > 1:
            self.algorithm.reset()
            self._reset_intersection_lock()
            self._reset_straight_counter()
        elif delta < 0:
            self._reset_intersection_lock()
            self.algorithm.reset()
        self.current_index = target
        self.file_list.selection_clear(0, tk.END)
        self.file_list.selection_set(self.current_index)
        self.file_list.see(self.current_index)
        self._load_current_frame()

    def _jump_to_frame(self) -> None:
        if not self.files or self.cache_generating:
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
            self._reset_intersection_lock()
            self._reset_straight_counter()
        elif target <= self.current_index:
            self._reset_intersection_lock()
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
        if self.cache_generating:
            return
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
            cached = self.frame_cache.get(self.current_index)
            if cached is not None and "result" in cached:
                self._apply_cached_result(cached)   # 走缓存回放，保证正倒放一致
            else:
                self._process_loaded()              # 无缓存时实时计算
            self._render()
            self._update_status(loaded.original_width, loaded.original_height)
        except Exception as exc:
            messagebox.showerror("加载失败", str(exc))

    def _adapt_loaded_image(self, gray: list[list[int]]) -> list[list[int]]:
        """BMP 已是摄像头原始方向（row0=小车近处），只拉伸不旋转。
        数组、算法统一使用 MCU 方向（row0=近处），与单片机一致。
        显示时由 _display_image 旋转180°还原小车视角。
        """
        width = self.width_var.get()
        height = self.height_var.get()
        mcu_rows = min(height, MyCarLineFitAlgorithm.simulation_height)
        return adapt_image(gray, "stretch", width, mcu_rows)

    def _refresh(self) -> None:
        if not self.files:
            return
        self._load_current_frame()
        # 算法相关参数已变更 → 防抖后自动重建缓存，保证缓存与参数一致
        self._schedule_cache_regen()

    def _process_loaded(self) -> None:
        if self.loaded_gray is None:
            return
        # 同步环岛可调参数到算法实例
        self.algorithm.roundabout_lost_threshold = self.roundabout_lost_threshold_var.get()
        self.algorithm.roundabout_bottom_lost_threshold = self.roundabout_bottom_lost_threshold_var.get()
        self.algorithm.roundabout_jump_threshold = self.roundabout_jump_threshold_var.get()
        self.algorithm.roundabout_stable_threshold = self.roundabout_stable_threshold_var.get()
        self.algorithm.roundabout_mid_col_dist = self.roundabout_mid_col_dist_var.get()
        self.algorithm.roundabout_mid_outward_rows = self.roundabout_mid_outward_rows_var.get()
        self.algorithm.roundabout_exit_slope_coeff = self.roundabout_exit_slope_coeff_var.get()
        self.result = self.algorithm.process(self.loaded_gray, self._params())
        self.aux_intersections = self._find_aux_intersections()
        self._update_intersection_lock()

    def _params(self) -> AlgorithmParams:
        return AlgorithmParams(
            image_width=self.width_var.get(),
            image_height=self.height_var.get(),
            near_rows=self.near_rows_var.get(),
            aim_row=self.aim_row_var.get(),
            white_is_road=self.white_is_road_var.get(),
        )

    def _render(self) -> None:
        self.canvas.delete("all")
        self.image_render_rect = None
        if self.loaded_gray is None:
            return
        overlay = self._overlay_points() if self.overlay_var.get() else []
        display_gray = self._display_image(self.loaded_gray)
        if not self.show_track_var.get():
            display_gray = [[255] * len(display_gray[0]) for _ in display_gray]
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
        show_legend = self.overlay_var.get()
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
        if self.overlay_var.get():
            self._draw_regression_lines(x, y, src_w, src_h, scale)
            self._draw_aux_intersections(x, y, src_w, src_h, scale)
        if self.overlay_var.get() and self.show_center_fit_var.get():
            self._draw_center_fit_curve(x, y, src_w, src_h, scale)
        if self.overlay_var.get() and self.show_s_curve_points_var.get():
            self._draw_s_curve_points(x, y, src_w, src_h, scale)
        if self.overlay_var.get() and self.show_cross_turn_points_var.get():
            self._draw_cross_turn_points(x, y, src_w, src_h, scale)
        if self.overlay_var.get() and self.show_roundabout_points_var.get():
            self._draw_roundabout_points(x, y, src_w, src_h, scale)
        if self.overlay_var.get():
            self._draw_control_boundary(x, y, src_w * scale, src_h, scale)
        if self.overlay_var.get() and self.show_aim_row_var.get():
            self._draw_aim_row_line(x, y, src_w, src_h, scale)
        if self.overlay_var.get() and self.show_guide_col_var.get():
            self._draw_guide_col_line(x, y, src_w, src_h, scale)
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

    def _draw_aim_row_line(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """绘制黄色横线，标记偏差计算行（MCU g_aim_row，1-based）。"""
        aim = max(1, min(height, self.aim_row_var.get()))
        mcu_row = aim - 1
        _col, display_row = self._display_point(0, mcu_row, width, height)
        y = image_y + display_row * scale + scale // 2
        x1 = image_x
        x2 = image_x + width * scale

        # 深色描边 + 亮黄主线，保证在黑白画面上清晰可见。
        self.canvas.create_line(x1, y, x2, y, fill="#17242b", width=4)
        self.canvas.create_line(x1, y, x2, y, fill="#ffd400", width=2)

        self.canvas.create_rectangle(
            x2 - 86, y - 9, x2, y + 9,
            fill="#17242b", outline="#17242b",
        )
        self.canvas.create_text(
            x2 - 6, y,
            text=f"偏差行 {aim}",
            fill="#ffd400", anchor="e",
            font=("Microsoft YaHei UI", 9, "bold"),
        )

    def _draw_guide_col_line(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """绘制黄色竖线，标记参考列（小车视角：最左187/最右0）。"""
        col = max(0, min(width - 1, self.guide_col_var.get()))
        display_col, _row = self._display_point(col, 0, width, height)
        x = image_x + display_col * scale + scale // 2
        y1 = image_y
        y2 = image_y + height * scale

        # 深色描边 + 亮黄主线，保证在黑白画面上清晰可见。
        self.canvas.create_line(x, y1, x, y2, fill="#17242b", width=4)
        self.canvas.create_line(x, y1, x, y2, fill="#ffd400", width=2)

        self.canvas.create_rectangle(
            x - 48, y2 - 18, x + 48, y2,
            fill="#17242b", outline="#17242b",
        )
        self.canvas.create_text(
            x, y2 - 9,
            text=f"列 {col}",
            fill="#ffd400", anchor="center",
            font=("Microsoft YaHei UI", 9, "bold"),
        )

    # ─── 偏差行/参考列标线拖拽 ─────────────────────────────
    def _hit_marker(self, canvas_x: int, canvas_y: int) -> str | None:
        """判断鼠标是否靠近偏差行横线或参考列竖线，返回目标标识。"""
        if self.image_render_rect is None or self.result is None:
            return None
        image_x, image_y, width, height, scale = self.image_render_rect
        tol = max(6, scale // 2)

        if self.show_aim_row_var.get():
            aim = self.aim_row_var.get()
            _c, display_row = self._display_point(0, aim - 1, width, height)
            aim_y = image_y + display_row * scale + scale // 2
            if abs(canvas_y - aim_y) <= tol:
                return "aim"

        if self.show_guide_col_var.get():
            col = self.guide_col_var.get()
            display_col, _r = self._display_point(col, 0, width, height)
            col_x = image_x + display_col * scale + scale // 2
            if abs(canvas_x - col_x) <= tol:
                return "col"
        return None

    def _on_canvas_motion(self, event: tk.Event) -> None:
        if not self.overlay_var.get():
            self.canvas.configure(cursor="")
            return
        target = self._hit_marker(event.x, event.y)
        cursor = ""
        if target == "aim":
            cursor = "sb_v_double_arrow"
        elif target == "col":
            cursor = "sb_h_double_arrow"
        self.canvas.configure(cursor=cursor)

    def _on_canvas_press(self, event: tk.Event) -> None:
        # annotation_mode_var 可能未定义（旧版标注功能残留），安全判断。
        if getattr(self, "annotation_mode_var", None) is not None \
                and self.annotation_mode_var.get():
            return
        self.drag_target = self._hit_marker(event.x, event.y)
        self.drag_start = (event.x, event.y)

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.drag_target is None or self.result is None:
            return
        point = self._canvas_to_image(event.x, event.y)
        if point is None:
            return
        column, row = point
        if self.drag_target == "aim":
            aim = max(1, min(self.result.height, row + 1))
            if aim != self.aim_row_var.get():
                self.aim_row_var.set(aim)
                self._process_loaded()   # 偏差行变化 → 重新计算偏差
                self._render()
                self._schedule_cache_regen()   # 偏差行影响缓存结果 → 防抖重建
        elif self.drag_target == "col":
            col = max(0, min(self.result.width - 1, column))
            if col != self.guide_col_var.get():
                self.guide_col_var.set(col)
                self._render()

    def _on_canvas_release(self, _event: tk.Event) -> None:
        self.drag_target = None
        self.drag_start = None

    @staticmethod
    def _mcu_regression(points: list[int], startline: int, endline: int) -> tuple[float, float]:
        """按 MCU regression() 复现：endline 不参与，平均值先做整数除法。"""
        startline = max(0, startline)
        endline = min(69, endline, len(points))
        sumlines = endline - startline
        if sumlines <= 0:
            return 0.0, 0.0

        sum_x = sum(range(startline, endline))
        sum_y = sum(points[row] for row in range(startline, endline))
        average_x = float(sum_x // sumlines)
        average_y = float(sum_y // sumlines)
        sum_up = sum(
            (points[row] - average_y) * (row - average_x)
            for row in range(startline, endline)
        )
        sum_down = sum((row - average_x) * (row - average_x) for row in range(startline, endline))
        b = 0.0 if sum_down == 0 else sum_up / sum_down
        a = average_y - b * average_x
        return a, b

    def _auxiliary_line_parameters(self) -> tuple[float, float, float, float] | None:
        """返回小车视角的左/右辅助线 (A_left, B_left, A_right, B_right)。"""
        if self.result is None:
            return None
        startline, endline = 0, min(50, self.result.height)
        if endline - startline < 2:
            return None
        _left_a, left_b = self._mcu_regression(self.result.left_edge, startline, endline)
        _right_a, right_b = self._mcu_regression(self.result.right_edge, startline, endline)
        aux_left_b = max(-1.2, min(-0.35, left_b))
        aux_right_b = max(0.35, min(1.2, right_b))
        # MyCar 数组列号与小车视角左右相反：小车左边界列号更大。
        # 因此向赛道内侧偏移 15 px 时，左辅助线减、右辅助线加。
        aux_left_a = self.result.left_edge[0] - 13
        aux_right_a = self.result.right_edge[0] + 13
        return aux_left_a, aux_left_b, aux_right_a, aux_right_b

    @staticmethod
    def _first_line_intersection(
        edge: list[int], intercept: float, slope: float
    ) -> tuple[float, float] | None:
        """按行号从小到大寻找边界折线与辅助直线的第一个交点。"""
        if not edge:
            return None
        previous_delta = edge[0] - intercept
        if abs(previous_delta) < 1e-6:
            return intercept, 0.0
        for row in range(1, len(edge)):
            line_column = intercept + slope * row
            delta = edge[row] - line_column
            if abs(delta) < 1e-6:
                return line_column, float(row)
            if previous_delta * delta < 0.0:
                ratio = abs(previous_delta) / (abs(previous_delta) + abs(delta))
                intersection_row = (row - 1) + ratio
                return intercept + slope * intersection_row, intersection_row
            previous_delta = delta
        return None

    def _find_aux_intersections(self) -> dict[str, tuple[float, float] | None]:
        """同时计算小车左右两侧：辅助线与对应边界的最近交点。"""
        params = self._auxiliary_line_parameters()
        if self.result is None or params is None:
            return {"left": None, "right": None}
        left_a, left_b, right_a, right_b = params
        return {
            "left": self._first_line_intersection(self.result.left_edge, left_a, left_b),
            "right": self._first_line_intersection(self.result.right_edge, right_a, right_b),
        }

    def _draw_regression_lines(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """显示 MCU regression() 的辅助左、辅助右两条诊断拟合线。"""
        if self.result is None:
            return
        aux_params = self._auxiliary_line_parameters()
        if aux_params is None:
            return
        aux_left_a, aux_left_b, aux_right_a, aux_right_b = aux_params

        lines = (
            (self.show_regression_aux_left_var.get(), aux_left_a, aux_left_b, "#ff4fa3", 2, (5, 3)),
            (self.show_regression_aux_right_var.get(), aux_right_a, aux_right_b, "#a94dff", 2, (5, 3)),
        )
        for enabled, intercept, slope, color, line_width, dash in lines:
            if not enabled:
                continue
            coords: list[int] = []
            for row in range(height):
                column = intercept + slope * row
                display_column, display_row = self._display_point(
                    round(column), row, width, height
                )
                coords.extend((
                    image_x + display_column * scale + scale // 2,
                    image_y + display_row * scale + scale // 2,
                ))
            self.canvas.create_line(*coords, fill="#17242b", width=line_width + 2, dash=dash)
            self.canvas.create_line(*coords, fill=color, width=line_width, dash=dash)

    @staticmethod
    def _fit_center_cubic(
        center_line: list[int], start: int, end: int
    ) -> tuple[float, float, float, float] | None:
        """用最小二乘法将中线拟合成三次多项式 x = a*y³ + b*y² + c*y + d。

        返回 (a, b, c, d)；数据不足或矩阵奇异时返回 None。
        """
        n = end - start
        if n < 4:
            return None
        # 构造 4×4 正规方程矩阵 X^T·X·coef = X^T·x
        # 设计矩阵列: [1, y, y², y³]，系数: [d, c, b, a]
        sy = sy2 = sy3 = sy4 = sy5 = sy6 = 0.0
        sx = sxy = sxty2 = sxty3 = 0.0
        for y in range(start, end):
            x = center_line[y]
            y2 = y * y
            y3 = y2 * y
            y4 = y3 * y
            y5 = y4 * y
            y6 = y5 * y
            sy += y
            sy2 += y2
            sy3 += y3
            sy4 += y4
            sy5 += y5
            sy6 += y6
            sx += x
            sxy += x * y
            sxty2 += x * y2
            sxty3 += x * y3
        mat = [
            [float(n), sy, sy2, sy3],
            [sy, sy2, sy3, sy4],
            [sy2, sy3, sy4, sy5],
            [sy3, sy4, sy5, sy6],
        ]
        rhs = [sx, sxy, sxty2, sxty3]
        # 高斯消元法求解 4×4 线性方程组
        for col in range(4):
            # 选主元
            pivot = col
            for r in range(col + 1, 4):
                if abs(mat[r][col]) > abs(mat[pivot][col]):
                    pivot = r
            if abs(mat[pivot][col]) < 1e-12:
                return None  # 矩阵奇异
            mat[col], mat[pivot] = mat[pivot], mat[col]
            rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
            pivot_val = mat[col][col]
            for r in range(col + 1, 4):
                factor = mat[r][col] / pivot_val
                if factor == 0:
                    continue
                for c in range(col, 4):
                    mat[r][c] -= factor * mat[col][c]
                rhs[r] -= factor * rhs[col]
        # 回代
        coef = [0.0] * 4
        for col in range(3, -1, -1):
            val = rhs[col]
            for c in range(col + 1, 4):
                val -= mat[col][c] * coef[c]
            coef[col] = val / mat[col][col]
        d, c, b, a = coef  # [d, c, b, a]
        return a, b, c, d

    def _draw_center_fit_curve(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """将中线全部行拟合为三次多项式曲线并叠加显示。"""
        if self.result is None:
            return
        center = self.result.center_line
        start = self.result.center_visible_start
        end = self.result.height
        if end - start < 4:
            return
        fit = self._fit_center_cubic(center, start, end)
        if fit is None:
            return
        a, b, c, d = fit
        coords: list[int] = []
        for row in range(height):
            col = a * row ** 3 + b * row ** 2 + c * row + d
            display_col, display_row = self._display_point(
                round(col), row, width, height
            )
            coords.extend((
                image_x + display_col * scale + scale // 2,
                image_y + display_row * scale + scale // 2,
            ))
        # 深色描边 + 橙色主线
        self.canvas.create_line(*coords, fill="#17242b", width=4)
        self.canvas.create_line(*coords, fill="#ff8c00", width=2)

    @staticmethod
    def _check_center_split(
        center_line: list[int], start: int, end: int
    ) -> bool:
        """扫描中线有效行，任意相邻行 abs(delta)>7 即判定断裂。

        十字补线激活时，传入的 center_line 已是补线后结果，直接扫描即可。
        """
        for row in range(start + 1, end):
            delta = center_line[row] - center_line[row - 1]
            if abs(delta) > 7:
                return True
        return False

    @staticmethod
    def _detect_s_curve_points(
        center_line: list[int], start: int, end: int
    ) -> list[tuple[int, int]]:
        """逐行检测中线趋势反转，返回确认的 S 弯道点列表。

        返回 [(row, trend), ...]，trend: 1=增转减, -1=减转增。
        去抖规则：趋势反转时先标记候选，连续 4 行新趋势持续才确认；
        中途变回旧趋势则判为噪点；x 不变的行直接跳过。
        """
        if end - start < 6:
            return []
        confirmed: list[tuple[int, int]] = []
        last_trend = 0       # 0=未确定, 1=增, -1=减
        candidate_row = -1   # 候选 S 弯道点行号
        candidate_trend = 0  # 候选点的新趋势
        confirm_count = 0    # 连续匹配候选新趋势的行数

        for row in range(start + 1, end):
            delta = center_line[row] - center_line[row - 1]
            if delta > 0:
                trend = 1
            elif delta < 0:
                trend = -1
            else:
                # x 不变：直接跳过，不参与候选验证
                continue

            if candidate_row >= 0:
                # 验证候选点
                if trend == candidate_trend:
                    confirm_count += 1
                    if confirm_count >= 4:
                        # 连续 4 行新趋势持续 → 确认 S 弯道点
                        confirmed.append((candidate_row, candidate_trend))
                        last_trend = candidate_trend
                        candidate_row = -1
                        candidate_trend = 0
                        confirm_count = 0
                else:
                    # 变回旧趋势 → 噪点，丢弃候选
                    candidate_row = -1
                    candidate_trend = 0
                    confirm_count = 0
            else:
                if last_trend == 0:
                    last_trend = trend
                elif trend != last_trend:
                    # 趋势反转 → 新候选
                    candidate_row = row
                    candidate_trend = trend
                    confirm_count = 0
        return confirmed

    def _draw_s_curve_points(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """在图上标注确认的 S 弯道点。"""
        if self.result is None:
            return
        center = self.result.center_line
        start = self.result.center_visible_start
        end = self.result.height
        points = self._detect_s_curve_points(center, start, end)
        if not points:
            return
        radius = max(4, scale)
        for row, _trend in points:
            col = center[row]
            display_col, display_row = self._display_point(col, row, width, height)
            cx = image_x + display_col * scale + scale // 2
            cy = image_y + display_row * scale + scale // 2
            # 深色描边 + 金色圆圈
            self.canvas.create_oval(
                cx - radius, cy - radius, cx + radius, cy + radius,
                fill="#17242b", outline="#17242b", width=1,
            )
            self.canvas.create_oval(
                cx - radius + 2, cy - radius + 2, cx + radius - 2, cy + radius - 2,
                fill="#ffd700", outline="#ffd700", width=1,
            )

    def _draw_aux_intersections(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """标出左右辅助线交点；当前锁定侧用更大圆圈强调。"""
        left = self.aux_intersections["left"]
        right = self.aux_intersections["right"]
        items = (
            ("left", left, self.show_regression_aux_left_var.get(), "左交", "#ff4fa3"),
            ("right", right, self.show_regression_aux_right_var.get(), "右交", "#a94dff"),
        )
        for _side, point, enabled, label, color in items:
            if point is None or not enabled:
                continue
            column, row = point
            display_column, display_row = self._display_point(
                round(column), round(row), width, height
            )
            x = image_x + display_column * scale + scale // 2
            y = image_y + display_row * scale + scale // 2
            is_locked = _side == self.locked_intersection_side
            radius = max(5, scale * (4 if is_locked else 3))
            self.canvas.create_oval(
                x - radius, y - radius, x + radius, y + radius,
                fill="#17242b", outline="#17242b", width=1,
            )
            self.canvas.create_oval(
                x - radius + 3, y - radius + 3, x + radius - 3, y + radius - 3,
                fill=color, outline=color, width=1,
            )
            self.canvas.create_text(
                x + radius + 4, y - radius - 3,
                text=f"{label} r={row:.1f}", fill=color, anchor="sw",
                font=("Microsoft YaHei UI", 9, "bold"),
            )

    def _draw_cross_turn_points(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """用圆/方块和准星显示拐点；斜入二次扫线找的新拐点用粉色方块区分。"""
        if self.result is None:
            return
        radius = max(8, scale * 3)
        for column, row, label, src in self.result.cross_turn_points:
            if src == "roundabout":
                continue
            if not (0 <= column < width and 0 <= row < height):
                continue
            column, row = self._display_point(column, row, width, height)
            x = image_x + column * scale + scale // 2
            y = image_y + row * scale + scale // 2
            is_diag = src == "diag"
            is_left = "左" in label
            if is_diag:
                color = "#ff69b4"   # 粉色：斜入二次扫线找的新拐点
            else:
                color = "#ff7a00" if is_left else "#d92cff"

            if is_diag:
                # 斜入新拐点：粉色方块
                self.canvas.create_rectangle(
                    x - radius, y - radius, x + radius, y + radius,
                    outline="#101820", width=6,
                )
                self.canvas.create_rectangle(
                    x - radius, y - radius, x + radius, y + radius,
                    fill=color, outline=color, width=3,
                )
            else:
                # 普通拐点：圆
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

            text = label if is_diag else label + " (d)"
            text_x = x + radius + 6 if is_left else x - radius - 6
            anchor = "w" if is_left else "e"
            self.canvas.create_text(
                text_x + 1, y + 1, text=text, fill="#101820", anchor=anchor,
                font=("Microsoft YaHei UI", 10, "bold"),
            )
            self.canvas.create_text(
                text_x, y, text=text, fill=color, anchor=anchor,
                font=("Microsoft YaHei UI", 10, "bold"),
            )

    def _draw_roundabout_points(
        self, image_x: int, image_y: int, width: int, height: int, scale: int
    ) -> None:
        """用菱形标记显示环岛拐点，与十字拐点（圆/方块）区分。"""
        if self.result is None:
            return
        pts = getattr(self.result, "roundabout_turn_points", [])
        if not pts:
            return
        display_top = self.result.center_visible_start
        radius = max(8, scale * 3)
        color = "#00bfff"   # 深天蓝：环岛拐点
        for col, row, label in pts:
            display_row = row + display_top
            if not (0 <= col < width and 0 <= display_row < height):
                continue
            dcol, drow = self._display_point(col, display_row, width, height)
            cx = image_x + dcol * scale + scale // 2
            cy = image_y + drow * scale + scale // 2
            # 菱形（区别于十字的圆形/方块）
            self.canvas.create_polygon(
                cx, cy - radius, cx + radius, cy, cx, cy + radius, cx - radius, cy,
                outline="#101820", width=6,
            )
            self.canvas.create_polygon(
                cx, cy - radius, cx + radius, cy, cx, cy + radius, cx - radius, cy,
                fill=color, outline=color, width=3,
            )
            # 准星
            self.canvas.create_line(
                cx - radius - 4, cy, cx + radius + 4, cy, fill=color, width=3)
            self.canvas.create_line(
                cx, cy - radius - 4, cx, cy + radius + 4, fill=color, width=3)
            # 标签
            self.canvas.create_text(
                cx + 1, cy - radius - 8 + 1, text=label, fill="#101820", anchor="s",
                font=("Microsoft YaHei UI", 10, "bold"),
            )
            self.canvas.create_text(
                cx, cy - radius - 8, text=label, fill=color, anchor="s",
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
        if self.show_center_fit_var.get():
            entries.append(("中线拟合", "#ff8c00"))
        if self.show_s_curve_points_var.get():
            entries.append(("S弯道点", "#ffd700"))
        regression_entries = (
            (self.show_regression_aux_left_var.get(), "辅助左线", "#ff4fa3"),
            (self.show_regression_aux_right_var.get(), "辅助右线", "#a94dff"),
        )
        entries.extend((label, color) for enabled, label, color in regression_entries if enabled)
        if self.result is not None and self.result.longest_white_left_col >= 0:
            if self.show_left_longest_var.get():
                entries.append(("左最长白列", "#ffc000"))
            if self.show_right_longest_var.get():
                entries.append(("右最长白列", "#b050ff"))
        if (self.result is not None and self.result.cross_active
                and self.show_cross_repair_var.get()
                and not self.show_raw_view_var.get()):
            entries.append(("十字补线", "#00a990"))
        if (self.result is not None
                and getattr(self.result, "roundabout_active", False)
                and not self.show_raw_view_var.get()):
            entries.append(("环岛补线", "#a020f0"))
        cross_pts = [p for p in self.result.cross_turn_points
                     ] if (self.result is not None
                           and self.result.cross_turn_points) else []
        cross_pts = [p for p in cross_pts if p[3] != "roundabout"]
        if cross_pts and self.show_cross_turn_points_var.get():
            entries.append(("拐点(diff 差分法)", "#ff7a00"))
            if any(src == "diag" for _c, _r, _l, src in cross_pts):
                entries.append(("斜入新拐点", "#ff69b4"))
        if (self.result is not None
                and getattr(self.result, "roundabout_turn_points", None)
                and self.show_roundabout_points_var.get()):
            entries.append(("环岛拐点", "#00bfff"))
        # 原始算法才有"控制分界"概念
        if self.algo_index == 0:
            entries.append(("控制分界", "#f2b72f"))
        if (self.result is not None and self.result.scene_name == "crossroad"
                and self.show_road_target_var.get()):
            entries.append(("路口目标", "#00a990"))
        if self.show_aim_row_var.get():
            entries.append(("偏差行", "#ffd400"))
        if self.show_guide_col_var.get():
            entries.append(("参考列", "#ffd400"))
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
        # 环岛补线专用颜色（紫色）
        ROUNDABOUT_COLOR = (160, 32, 240)

        # 原始视图：勾选后始终显示最初搜线（最长白列扫出、补线前）的边界与中线，
        # 不依赖是否十字补线，让环岛/弯道等所有帧都能看到最原始的线。
        raw_view = self.show_raw_view_var.get()

        has_cross = (self.result.cross_active
                     and self.result.cross_repaired_left
                     and self.result.cross_repaired_right)

        for y in range(self.result.height):
            # 原始视图：十字帧显示补线/归线前的原始边界与中线，缺口行（无真实边界）不显示。
            if raw_view:
                left = self.result.left_edge_raw[y]
                right = self.result.right_edge_raw[y]
                center = self.result.center_line_raw[y]
                left_visible = (
                    not self.result.left_edge_visible
                    or (y < len(self.result.left_edge_visible) and self.result.left_edge_visible[y])
                )
                right_visible = (
                    not self.result.right_edge_visible
                    or (y < len(self.result.right_edge_visible) and self.result.right_edge_visible[y])
                )
                if left_visible and self.show_left_edge_var.get():
                    points.append((left, y, (255, 60, 60)))
                if right_visible and self.show_right_edge_var.get():
                    points.append((right, y, (40, 140, 255)))
                if y >= center_start and self.show_center_line_var.get():
                    points.append((center, y, (30, 255, 80)))
                continue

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

            # 十字补线区域用青色，环岛补线区域用紫色，普通区域用红/蓝
            has_roundabout = (getattr(self.result, "roundabout_repaired", None) is not None
                              and len(self.result.roundabout_repaired) > 0)
            is_left_repaired = (has_cross and y < len(self.result.cross_repaired_left)
                                and self.result.cross_repaired_left[y])
            is_right_repaired = (has_cross and y < len(self.result.cross_repaired_right)
                                 and self.result.cross_repaired_right[y])
            is_center_repaired = (has_cross and y < len(self.result.cross_repaired_center)
                                  and self.result.cross_repaired_center[y])
            is_roundabout = (has_roundabout and y < len(self.result.roundabout_repaired)
                             and self.result.roundabout_repaired[y])

            show_left = ((is_left_repaired and self.show_cross_repair_var.get())
                         or (not is_left_repaired and self.show_left_edge_var.get()))
            show_right = ((is_right_repaired and self.show_cross_repair_var.get())
                          or (not is_right_repaired and self.show_right_edge_var.get()))
            # 原始无效行隐藏；十字/环岛补线的边界不受原始可见范围限制。
            # 环岛归线改写的行也照常显示，但颜色统一用左右的普通红/蓝，不用紫色。
            if (left_visible or is_left_repaired or is_roundabout) and show_left:
                if is_left_repaired:
                    points.append((left, y, CROSS_COLOR))
                else:
                    points.append((left, y, (255, 60, 60)))
            if (right_visible or is_right_repaired or is_roundabout) and show_right:
                if is_right_repaired:
                    points.append((right, y, CROSS_COLOR))
                else:
                    points.append((right, y, (40, 140, 255)))
            if y < center_start:
                continue
            if is_center_repaired or is_roundabout:
                if not self.show_cross_repair_var.get():
                    continue
            elif not self.show_center_line_var.get():
                continue
            if is_roundabout:
                points.append((center, y, ROUNDABOUT_COLOR))
            else:
                points.append((center, y, (30, 255, 80)))

        # 最长白列：从近车端(row0)向上数，该列连续白色像素的行数 = 有效搜线范围。
        # 左最长白列（黄虚线）= 小车左边界搜索的起始列，范围上限 row < left_max_count。
        # 右最长白列（紫虚线）= 小车右边界搜索的起始列，范围上限 row < right_max_count。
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
        # 环岛最长白列（状态3/4专用，灰色竖线）：竖线从底部第0行只画到该白列白区顶行
        # （roundabout_longest_*_row），白区顶行以上不画竖线，留出环岛归线出来的左右边界。
        # 左右各一个最长白列列。出现即自动显示，未触发重扫的帧字段为 -1 自然消失。
        snd_left = getattr(self.result, "roundabout_longest_left_col", -1)
        snd_right = getattr(self.result, "roundabout_longest_right_col", -1)
        snd_row = getattr(self.result, "roundabout_longest_thresh_row", -1)
        snd_left_top = getattr(self.result, "roundabout_longest_left_row", -1)
        snd_right_top = getattr(self.result, "roundabout_longest_right_row", -1)
        if snd_row >= 0:
            gray = (128, 128, 128)
            for snd_col, snd_top in ((snd_left, snd_left_top), (snd_right, snd_right_top)):
                if 0 <= snd_col < self.result.width and snd_top > 0:
                    top = min(snd_top, self.result.height)
                    for y in range(0, top, 2):
                        points.append((snd_col, y, gray))
                        if y + 1 < top:
                            points.append((snd_col, y + 1, gray))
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
        self._update_aux_intersection_info()
        path = self.files[self.current_index]
        self.frame_var.set(f"{self.current_index + 1:04d} / {len(self.files):04d} · {os.path.basename(path)}")
        self.frame_position_var.set(f"第 {self.current_index + 1} / {len(self.files)} 张")
        self.frame_jump_var.set(str(self.current_index + 1))
        self.frame_slider_var.set(self.current_index + 1)
        self.deviation_var.set(f"{self.result.deviation:+d} px")
        if self.result.line_valid:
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
        rstage = int(getattr(self.result, "roundabout_return_stage", 0))
        if rstage in (1, 2):
            stage_name = "阶段一" if rstage == 1 else "阶段二"
            status_suffix += f"  环岛归线:{stage_name}"
        self.status_var.set(
            f"原图 {original_w} x {original_h}    工作图 {self.result.width} x {self.result.height}    "
            f"有效行 {self.result.valid_rows}/{self.result.height}    "
            f"中线可见 {self.result.height - self.result.center_visible_start}/{self.result.height}    "
            f"边界可见 左{sum(self.result.left_edge_visible) if self.result.left_edge_visible else self.result.height} "
            f"右{sum(self.result.right_edge_visible) if self.result.right_edge_visible else self.result.height}    "
            f"Otsu {self.result.thresholds}"
            + status_suffix
        )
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
