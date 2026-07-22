#!/usr/bin/env python3
"""
SD 卡图像下载工具

通过 WCH-LINK 串口（UART8 C4/C5, 921600 baud）从 MCU 接收赛道图像，
自动还原为 BMP 文件。支持命名标记，方便区分不同测试。

用法：
  直接运行（GUI）：  python sd_download_receiver.py
  命令行指定端口：   python sd_download_receiver.py COM5
"""

from __future__ import annotations

import os
import struct
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

MAGIC_START   = 0xFEEDBEEF
MAGIC_END     = 0xDEADBEEF
APP_DIR       = os.path.dirname(os.path.abspath(__file__))
HOST_DIR       = os.path.dirname(APP_DIR)          # D:\MRS\host_computer
DEFAULT_OUT    = os.path.join(HOST_DIR, "sd_frames")  # 默认保存目录
DEFAULT_BAUD   = 921600


# ─── BMP 写入 ─────────────────────────────────────────────────
def write_bmp(path: str, width: int, height: int, pixels: bytes) -> None:
    row_size = ((width + 3) // 4) * 4
    file_size = 14 + 40 + 1024 + row_size * height
    with open(path, "wb") as f:
        f.write(b"BM")
        f.write(struct.pack("<I", file_size))
        f.write(struct.pack("<HH", 0, 0))
        f.write(struct.pack("<I", 14 + 40 + 1024))
        f.write(struct.pack("<I", 40))
        f.write(struct.pack("<i", width)); f.write(struct.pack("<i", height))
        f.write(struct.pack("<H", 1));    f.write(struct.pack("<H", 8))
        f.write(struct.pack("<I", 0));    f.write(struct.pack("<I", 0))
        f.write(struct.pack("<i", 0));    f.write(struct.pack("<i", 0))
        f.write(struct.pack("<I", 256));  f.write(struct.pack("<I", 0))
        for i in range(256):
            f.write(bytes([i, i, i, 0]))
        for y in range(height - 1, -1, -1):
            f.write(pixels[y * width : y * width + width])
            f.write(b"\x00" * (row_size - width))


# ─── 串口接收（后台线程）───────────────────────────────────────
def receive_thread(port, baud, out_dir, name, status_cb, progress_cb, done_cb):
    try:
        import serial
    except ImportError:
        status_cb("错误: 请安装 pyserial  (pip install pyserial)")
        done_cb(False, "")
        return
    try:
        ser = serial.Serial(port, baud, timeout=5.0)
    except Exception as e:
        status_cb(f"无法打开 {port}: {e}")
        done_cb(False, "")
        return

    status_cb(f"已连接 {port} @ {baud}，等待 MCU 发送...")

    buf = bytearray()
    while True:
        ch = ser.read(1)
        if not ch:
            status_cb("超时: 未收到数据，请在 MCU 上进入 Download 并按 Enter")
            ser.close()
            done_cb(False, "")
            return
        buf.append(ch[0])
        if len(buf) > 4:
            buf = buf[-4:]
        if len(buf) == 4:
            magic, = struct.unpack_from("<I", buf, 0)
            if magic == MAGIC_START:
                break

    header = ser.read(6)
    if len(header) < 6:
        status_cb("页头读取失败")
        ser.close()
        done_cb(False, "")
        return

    total_frames, = struct.unpack_from("<I", header, 0)
    width,       = struct.unpack_from("<H", header, 2)
    height,      = struct.unpack_from("<H", header, 4)

    # 命名子目录：{时间戳}_{用户命名}
    ts = time.strftime("%m%d_%H%M%S")
    tag = name.strip().replace(" ", "_") if name.strip() else "run"
    dirname = f"{ts}_{tag}"
    save_dir = os.path.join(out_dir, dirname)
    os.makedirs(save_dir, exist_ok=True)

    pixel_bytes = width * height
    frame_size  = 2 + pixel_bytes
    received    = 0

    for frame_idx in range(total_frames):
        data = ser.read(frame_size)
        if len(data) < frame_size:
            status_cb(f"接收中断: {received}/{total_frames}")
            break
        pixels = data[2 : 2 + pixel_bytes]
        out_path = os.path.join(save_dir, f"frame_{frame_idx:04d}.bmp")
        write_bmp(out_path, width, height, pixels)
        received += 1
        progress_cb(received, total_frames, f"接收中 {received}/{total_frames}")

    end_data = ser.read(4)
    ok = (len(end_data) == 4 and struct.unpack_from("<I", end_data, 0)[0] == MAGIC_END)
    ser.close()

    status_cb(f"完成! {received} 帧  →  {save_dir}")
    done_cb(True, save_dir)


# ─── GUI ──────────────────────────────────────────────────────
class DownloaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SD 卡图像下载")
        self.root.geometry("520x480")
        self.root.resizable(False, False)
        self.root.configure(bg="#f7f8f8")
        self.out_dir = DEFAULT_OUT
        os.makedirs(self.out_dir, exist_ok=True)
        self.running = False
        self._build_ui()

    def _build_ui(self):
        h = tk.Frame(self.root, bg="#eaf2f4", padx=20, pady=12)
        h.pack(fill="x")
        tk.Label(h, text="从 MCU 下载赛道图像", font=("Microsoft YaHei UI", 14, "bold"),
                 fg="#1d4a54", bg="#eaf2f4").pack(anchor="w")
        tk.Label(h, text="UART8 C4/C5  →  921600 baud  →  WCH-LINK USB",
                 font=("Microsoft YaHei UI", 9), fg="#5a7a84", bg="#eaf2f4").pack(anchor="w", pady=(2, 0))

        b = tk.Frame(self.root, bg="#f7f8f8", padx=20, pady=16)
        b.pack(fill="both", expand=True)

        # 串口
        r0 = tk.Frame(b, bg="#f7f8f8"); r0.pack(fill="x", pady=(0, 10))
        tk.Label(r0, text="串口号", font=("Microsoft YaHei UI", 10), bg="#f7f8f8",
                 width=10, anchor="w").pack(side="left")
        self.port_var = tk.StringVar(value="COM3")
        ttk.Entry(r0, textvariable=self.port_var, width=14, font=("Consolas", 12)).pack(side="left", padx=(0, 10))
        tk.Label(r0, text="设备管理器 → 端口 中查看", font=("Microsoft YaHei UI", 8),
                 fg="#88989e", bg="#f7f8f8").pack(side="left")

        # 波特率
        r1 = tk.Frame(b, bg="#f7f8f8"); r1.pack(fill="x", pady=(0, 10))
        tk.Label(r1, text="波特率", font=("Microsoft YaHei UI", 10), bg="#f7f8f8",
                 width=10, anchor="w").pack(side="left")
        self.baud_var = tk.StringVar(value=str(DEFAULT_BAUD))
        ttk.Combobox(r1, textvariable=self.baud_var, width=14,
                     values=("115200", "460800", "921600", "2000000"),
                     state="readonly", font=("Consolas", 11)).pack(side="left", padx=(0, 10))
        tk.Label(r1, text="默认 921600，与 MCU 一致", font=("Microsoft YaHei UI", 8),
                 fg="#88989e", bg="#f7f8f8").pack(side="left")

        # 保存到
        r2 = tk.Frame(b, bg="#f7f8f8"); r2.pack(fill="x", pady=(0, 10))
        tk.Label(r2, text="保存到", font=("Microsoft YaHei UI", 10), bg="#f7f8f8",
                 width=10, anchor="w").pack(side="left")
        f2 = tk.Frame(r2, bg="#ffffff", highlightbackground="#cbd7da", highlightthickness=1)
        f2.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.out_label = tk.Label(f2, text=self.out_dir, anchor="w", padx=8, pady=4,
                                  bg="#ffffff", fg="#88989e", font=("Microsoft YaHei UI", 9))
        self.out_label.pack(fill="x")
        ttk.Button(r2, text="浏览", command=self._choose_dir, width=6).pack(side="left")

        # 命名标记
        r3 = tk.Frame(b, bg="#f7f8f8"); r3.pack(fill="x", pady=(0, 14))
        tk.Label(r3, text="命名", font=("Microsoft YaHei UI", 10), bg="#f7f8f8",
                 width=10, anchor="w").pack(side="left")
        self.name_var = tk.StringVar(value="赛道测试")
        ttk.Entry(r3, textvariable=self.name_var, width=20, font=("Microsoft YaHei UI", 11)).pack(side="left", padx=(0, 10))
        tk.Label(r3, text="自动加时间戳前缀  →  如: 0720_1430_赛道测试",
                 font=("Microsoft YaHei UI", 8), fg="#88989e", bg="#f7f8f8").pack(side="left")

        # 进度
        self.progress = ttk.Progressbar(b, mode="determinate", length=460)
        self.progress.pack(fill="x", pady=(0, 6))

        # 状态
        self.status_var = tk.StringVar(value="就绪  —  接好 WCH-LINK，MCU 上进入 Download 并按 Enter")
        tk.Label(b, textvariable=self.status_var, font=("Microsoft YaHei UI", 9),
                 fg="#40535c", bg="#f7f8f8", anchor="w", justify="left",
                 wraplength=460).pack(fill="x", pady=(0, 14))

        # 按钮
        br = tk.Frame(b, bg="#f7f8f8"); br.pack(fill="x")
        self.start_btn  = ttk.Button(br, text="开始接收", command=self._start, width=14)
        self.start_btn.pack(side="left")
        self.open_btn   = ttk.Button(br, text="用上位机打开", command=self._open_viewer,
                                     state="disabled", width=14)
        self.open_btn.pack(side="left", padx=10)
        ttk.Button(br, text="关闭", command=self.root.destroy, width=8).pack(side="right")

        # 说明
        tip = tk.Frame(b, bg="#f7f8f8"); tip.pack(fill="x", pady=(16, 0))
        tk.Label(tip, text=(
            "步骤:\n"
            " 1. 将 WCH-LINK USB 线插入电脑\n"
            " 2. 设备管理器 → 端口  查看串口号 (如 COM3)\n"
            " 3. MCU OLED: Photo Record → Enter 开始 → 跑一圈 → Enter 停止\n"
            " 4. MCU OLED: Download  →  Enter 开始发送\n"
            " 5. 本工具: 输入命名 → 点「开始接收」\n"
            " 6. 完成后点「用上位机打开」直接回放"
        ), font=("Microsoft YaHei UI", 8), fg="#88989e", bg="#f7f8f8", justify="left").pack(anchor="w")

    def _choose_dir(self):
        d = filedialog.askdirectory(title="选择保存文件夹", initialdir=APP_DIR)
        if d:
            self.out_dir = d
            self.out_label.config(text=d, fg="#2a3b43")

    def _start(self):
        if self.running:
            return
        port = self.port_var.get().strip()
        if not port:
            messagebox.showwarning("缺少串口", "请输入串口号，例如 COM3"); return

        os.makedirs(self.out_dir, exist_ok=True)

        self.running = True
        self.start_btn.config(state="disabled")
        self.open_btn.config(state="disabled")
        self.progress.config(value=0)
        self.status_var.set("等待 MCU 发送数据...")

        t = threading.Thread(target=receive_thread, args=(
            port, int(self.baud_var.get()), self.out_dir, self.name_var.get(),
            self._on_status, self._on_progress, self._on_done), daemon=True)
        t.start()

    def _on_status(self, msg):     self.root.after(0, lambda: self.status_var.set(msg))
    def _on_progress(self, r, t, msg):
        def u(): self.progress.config(maximum=t, value=r); self.status_var.set(msg)
        self.root.after(0, u)
    def _on_done(self, ok, d):
        def u():
            self.running = False
            self.start_btn.config(state="normal")
            if ok: self.open_btn.config(state="normal"); self.out_dir = d
        self.root.after(0, u)

    def _open_viewer(self):
        if self.out_dir and os.path.isdir(self.out_dir):
            os.startfile(self.out_dir)
            messagebox.showinfo("提示",
                f"图片保存在:\n{self.out_dir}\n\n"
                "打开上位机 →「打开数据集文件夹」选择此目录即可逐帧回放")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        import serial
        port = sys.argv[1]
        out  = os.path.join(APP_DIR, "..", "sd_frames")
        os.makedirs(out, exist_ok=True)

        def _s(msg): print(msg)
        def _p(r, t, msg): print(f"  [{r}/{t}]")
        def _d(ok, d):
            print(f"{'OK' if ok else 'FAIL'} -> {d}")
            if ok and os.name == "nt": os.startfile(d)

        receive_thread(port, DEFAULT_BAUD, out, "run", _s, _p, _d)
    else:
        root = tk.Tk()
        DownloaderApp(root)
        root.mainloop()
