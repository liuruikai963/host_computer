"""Tkinter receive and replay window for MCU SD Record v1."""
from __future__ import annotations

import os
import struct
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from image_io import gray_to_ppm
from sd_record_protocol import FRAME_SIZE, HEADER_MAGIC, HEADER_SIZE, ProtocolError, RecordArchive, RecordFrame, parse_frame, parse_header, validate_frame


STATE_NAMES = ("READY", "REC", "FULL", "STOP", "LINE LOST", "TIMEOUT", "ERROR")
REPLY_HEAD = b"\xA5\x5A"
REPLY_OK = 0x06
REPLY_RETRY = 0x15
REPLY_HEADER = 0xFFFFFFFF
REPLY_MAX_RETRY = 5
FRAME_IDLE_TIMEOUT = 1.2
FRAME_PACKET_MAGIC = b"SDFR"
FRAME_PACKET_HEADER_SIZE = 8


def _read_exact(ser, length: int, stop: threading.Event, progress, idle_timeout: float | None = None) -> bytes | None:
    data = bytearray()
    last_data_at = time.monotonic()
    while len(data) < length and not stop.is_set():
        part = ser.read(min(4096, length - len(data)))
        if not part:
            if idle_timeout is not None and time.monotonic() - last_data_at >= idle_timeout:
                return None
            continue
        data.extend(part); progress(len(part)); last_data_at = time.monotonic()
    return bytes(data) if len(data) == length else None


def _send_reply(ser, command: int, frame_index: int) -> None:
    body = REPLY_HEAD + bytes((command,)) + struct.pack("<I", frame_index)
    ser.write(body + bytes((sum(body) & 0xFF,)))
    ser.flush()


def _read_record_header(ser, stop: threading.Event, progress, status) -> tuple[bytes, object] | None:
    """在连续串口流中寻找 SRUN，并只接受 CRC/字段均正确的完整记录头。"""
    matched = 0
    while not stop.is_set():
        byte = _read_exact(ser, 1, stop, progress)
        if byte is None:
            return None
        if byte[0] == HEADER_MAGIC[matched]:
            matched += 1
            if matched < len(HEADER_MAGIC):
                continue
            tail = _read_exact(ser, HEADER_SIZE - len(HEADER_MAGIC), stop, progress, FRAME_IDLE_TIMEOUT)
            if tail is None:
                if stop.is_set():
                    return None
                _send_reply(ser, REPLY_RETRY, REPLY_HEADER)
                matched = 0
                continue
            raw = HEADER_MAGIC + tail
            try:
                return raw, parse_header(raw)
            except ProtocolError as exc:
                status(f"发现 SRUN 但记录头无效：{exc}；请重新按 Playback")
                _send_reply(ser, REPLY_RETRY, REPLY_HEADER)
                matched = 0
        else:
            # 当前字节也可能是下一段 Magic 的首字节。
            matched = 1 if byte[0] == HEADER_MAGIC[0] else 0
    return None


class _FramePacketReader:
    """Recover framed one-way packets after a damaged frame."""
    def __init__(self) -> None:
        self.buffer = bytearray()

    def next(self, ser, stop: threading.Event, progress) -> tuple[int, bytes] | None:
        last_data_at = time.monotonic()
        while not stop.is_set():
            marker_at = self.buffer.find(FRAME_PACKET_MAGIC)
            if marker_at >= 0 and len(self.buffer) >= marker_at + FRAME_PACKET_HEADER_SIZE + FRAME_SIZE:
                index = struct.unpack_from("<I", self.buffer, marker_at + 4)[0]
                start = marker_at + FRAME_PACKET_HEADER_SIZE
                raw = bytes(self.buffer[start:start + FRAME_SIZE])
                del self.buffer[:start + FRAME_SIZE]
                return index, raw
            if marker_at < 0 and len(self.buffer) > len(FRAME_PACKET_MAGIC) - 1:
                del self.buffer[:-(len(FRAME_PACKET_MAGIC) - 1)]
            part = ser.read(512)
            if part:
                self.buffer.extend(part)
                progress(len(part))
                last_data_at = time.monotonic()
            elif time.monotonic() - last_data_at >= FRAME_IDLE_TIMEOUT:
                return None
        return None


class SDRecordWindow(tk.Toplevel):
    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.title("SD 记录接收与回放")
        self.geometry("1160x760"); self.minsize(900, 620)
        self.configure(bg="#edf0f1")
        self.stop_event = threading.Event(); self.receiving = False
        self.header = None; self.frames: list[bytes] = []; self.frame_indices: list[int] = []; self.missing_frames: list[int] = []; self.current = 0; self.playing = False; self.photo = None
        self._updating_slider = False
        self.port_var = tk.StringVar(); self.baud_var = tk.StringVar(value="921600"); self.name_var = tk.StringVar(value="run")
        self.output_var = tk.StringVar(value=os.path.join(os.path.dirname(__file__), "sd_records"))
        self.status_var = tk.StringVar(value="选择串口后点击开始接收，再在 MCU 的 SD Card → Playback 中执行发送")
        self.progress_var = tk.StringVar(value="0 / 0 帧  ·  0 B/s  ·  CRC 正确 0，错误 0")
        self.frame_var = tk.StringVar(value="尚未接收记录"); self.metrics_var = tk.StringVar(value="")
        self.rotate_var = tk.BooleanVar(value=True); self.left_var = tk.BooleanVar(value=True); self.right_var = tk.BooleanVar(value=True); self.center_var = tk.BooleanVar(value=True)
        self.play_speed_var = tk.StringVar(value="1x")
        self._build(); self._refresh_ports()

    def _build(self) -> None:
        top = ttk.Frame(self, padding=12); top.pack(fill="x")
        ttk.Label(top, text="SD 训练记录", font=("Microsoft YaHei UI", 15, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(top, text="UART3 B10 → PC RX · 921600 · 单向双副本回放").grid(row=1, column=0, sticky="w", pady=(2, 8))
        form = ttk.Frame(top); form.grid(row=2, column=0, sticky="ew"); form.columnconfigure(7, weight=1)
        ttk.Label(form, text="串口").grid(row=0,column=0,sticky="w"); self.port_combo=ttk.Combobox(form,textvariable=self.port_var,width=12,state="readonly"); self.port_combo.grid(row=0,column=1,padx=4)
        ttk.Button(form,text="刷新",command=self._refresh_ports).grid(row=0,column=2,padx=(0,12))
        ttk.Label(form,text="波特率").grid(row=0,column=3); ttk.Combobox(form,textvariable=self.baud_var,values=("921600",),width=10,state="readonly").grid(row=0,column=4,padx=4)
        ttk.Label(form,text="名称").grid(row=0,column=5); ttk.Entry(form,textvariable=self.name_var,width=13).grid(row=0,column=6,padx=4)
        self.start_btn=ttk.Button(form,text="开始接收",command=self._start); self.start_btn.grid(row=0,column=7,sticky="w",padx=8)
        self.stop_btn=ttk.Button(form,text="停止",command=self._stop,state="disabled"); self.stop_btn.grid(row=0,column=8)
        ttk.Button(form,text="打开已保存记录",command=self._open_archive).grid(row=0,column=9,padx=(8,0))
        ttk.Label(top,text="保存目录").grid(row=3,column=0,sticky="w",pady=(8,0)); ttk.Entry(top,textvariable=self.output_var).grid(row=4,column=0,sticky="ew"); ttk.Button(top,text="浏览",command=self._choose_output).grid(row=4,column=1,padx=(6,0))
        ttk.Progressbar(top,mode="determinate",length=600).grid(row=5,column=0,sticky="ew",pady=(8,2)); self.progress=top.winfo_children()[-1]
        ttk.Label(top,textvariable=self.progress_var).grid(row=6,column=0,sticky="w"); ttk.Label(top,textvariable=self.status_var,foreground="#40535c").grid(row=7,column=0,sticky="w",pady=(3,0))
        body=ttk.PanedWindow(self,orient="horizontal"); body.pack(fill="both",expand=True,padx=12,pady=(0,12))
        controls=ttk.Frame(body,padding=8); body.add(controls,weight=0)
        nav=ttk.LabelFrame(controls,text="回放",padding=8); nav.pack(fill="x")
        ttk.Button(nav,text="上一帧",command=lambda:self._move(-1)).grid(row=0,column=0,padx=2); self.play_btn=ttk.Button(nav,text="播放",command=self._toggle_play); self.play_btn.grid(row=0,column=1,padx=2); ttk.Button(nav,text="下一帧",command=lambda:self._move(1)).grid(row=0,column=2,padx=2)
        ttk.Label(nav,text="速率").grid(row=0,column=3,padx=(8,2)); ttk.Combobox(nav,textvariable=self.play_speed_var,values=("0.25x","0.5x","1x","2x","4x","8x"),width=6,state="readonly").grid(row=0,column=4)
        ttk.Label(nav,textvariable=self.frame_var).grid(row=1,column=0,columnspan=3,sticky="w",pady=(7,0))
        self.slider=ttk.Scale(nav,from_=0,to=0,command=self._slider_changed); self.slider.grid(row=2,column=0,columnspan=3,sticky="ew",pady=(5,0))
        options=ttk.LabelFrame(controls,text="叠加显示",padding=8); options.pack(fill="x",pady=(10,0))
        for row,(text,var) in enumerate((("旋转 180°",self.rotate_var),("左边界",self.left_var),("右边界",self.right_var),("中线",self.center_var))): ttk.Checkbutton(options,text=text,variable=var,command=self._render).grid(row=row,column=0,sticky="w")
        ttk.Label(options,text="黄色线：MCU 实际目标行").grid(row=4,column=0,sticky="w",pady=(6,0))
        ttk.Label(controls,textvariable=self.metrics_var,justify="left",wraplength=240).pack(fill="x",pady=(12,0))
        view=ttk.Frame(body,padding=8); body.add(view,weight=1); self.canvas=tk.Canvas(view,bg="#202a30",highlightthickness=0); self.canvas.pack(fill="both",expand=True); self.canvas.bind("<Configure>",lambda _e:self._render())

    def _refresh_ports(self) -> None:
        try:
            from serial.tools import list_ports
            ports=[p.device for p in list_ports.comports()]; self.port_combo["values"]=ports
            if ports:
                current = self.port_var.get()
                if current == "COM3":
                    return
                if "COM3" in ports:
                    self.port_var.set("COM3")
                elif current not in ports:
                    self.port_var.set(ports[0])
        except ImportError: self.status_var.set("缺少 pyserial：请执行 pip install pyserial")

    def _choose_output(self) -> None:
        path=filedialog.askdirectory(initialdir=self.output_var.get());
        if path: self.output_var.set(path)

    def _open_archive(self) -> None:
        """重新打开已接收的 record.bin，支持关闭程序后继续查看回放。"""
        path = filedialog.askopenfilename(
            title="选择已保存的 record.bin",
            initialdir=self.output_var.get(),
            filetypes=(("SD 记录", "record.bin"), ("二进制文件", "*.bin"), ("所有文件", "*.*")),
        )
        if not path:
            return
        try:
            with open(path, "rb") as f:
                raw = f.read()
            if len(raw) < HEADER_SIZE:
                raise ProtocolError("文件小于记录头长度")
            header = parse_header(raw[:HEADER_SIZE])
            expected = HEADER_SIZE + header.frame_count * FRAME_SIZE
            available_frames = max(0, (len(raw) - HEADER_SIZE) // FRAME_SIZE)
            trailing_bytes = max(0, (len(raw) - HEADER_SIZE) % FRAME_SIZE)
            readable_frames = min(header.frame_count, available_frames)
            warnings: list[str] = []
            if len(raw) < expected:
                warnings.append(
                    f"文件尾部不完整：声明 {header.frame_count} 帧，实际只有 {available_frames} 个完整帧"
                )
            if trailing_bytes:
                warnings.append(f"文件末尾还有 {trailing_bytes} 字节不完整数据，已忽略")
            frames = []
            frame_indices = []
            for index in range(readable_frames):
                start = HEADER_SIZE + index * FRAME_SIZE
                frame = raw[start:start + FRAME_SIZE]
                try:
                    frame_index = struct.unpack_from("<I", frame, 8)[0] if frame[:4] == b"FRME" else index
                    parse_frame(frame, header, frame_index)
                except ProtocolError as exc:
                    warnings.append(f"第 {index} 帧损坏，后续数据不再加载：{exc}")
                    break
                frames.append(frame)
                frame_indices.append(frame_index)
            if not frames:
                raise ProtocolError("没有可回放的完整且 CRC 正确帧")
            self.header, self.frames, self.frame_indices = header, frames, frame_indices
            self.missing_frames = [i for i in range(header.frame_count) if i not in set(frame_indices)]
            self.progress.configure(maximum=max(1, len(frames)), value=len(frames))
            if warnings:
                self.progress_var.set(f"已打开前 {len(frames)} 帧 · 后续截断或损坏，已忽略")
                self.status_var.set(f"部分打开：{os.path.basename(os.path.dirname(path))}")
                messagebox.showwarning("记录不完整", "\n".join(warnings) + f"\n\n已加载前 {len(frames)} 帧，可正常回放。", parent=self)
            else:
                self.progress_var.set(f"已打开 {len(frames)} 帧本地记录 · CRC 全部校验通过")
                self.status_var.set(f"已打开：{os.path.basename(os.path.dirname(path))}")
            self.slider.configure(to=max(0, len(frames) - 1))
            self._show(0)
        except Exception as exc:
            messagebox.showerror("打开记录失败", str(exc), parent=self)

    def _start(self) -> None:
        if not self.port_var.get(): messagebox.showwarning("缺少串口","请选择 MCU 对应的 COM 口"); return
        port, baud, output, name = self.port_var.get(), int(self.baud_var.get()), self.output_var.get(), self.name_var.get()
        os.makedirs(output,exist_ok=True); self.stop_event.clear(); self.receiving=True; self.start_btn.configure(state="disabled"); self.stop_btn.configure(state="normal")
        self.status_var.set("正在打开串口，请暂时不要按 MCU Playback..."); threading.Thread(target=self._receive_worker,args=(port,baud,output,name),daemon=True).start()

    def _stop(self) -> None: self.stop_event.set(); self.status_var.set("正在停止接收...")

    def _receive_worker(self, port: str, baud: int, output: str, name: str) -> None:
        ser = None; archive = None
        try:
            import serial
            ser=serial.Serial(port,baud,timeout=0.1,write_timeout=1.0, xonxoff=False, rtscts=False, dsrdtr=False)
            ser.reset_input_buffer()
            started=time.monotonic(); bytes_seen=0
            def count(n:int)->None:
                nonlocal bytes_seen
                bytes_seen+=n
            self._ui(lambda: self.status_var.set(
                f"{port} 已打开 @ {baud}，现在可以在 MCU 上按 Playback"))
            found = _read_record_header(
                ser, self.stop_event, count,
                lambda message: self._ui(lambda message=message: self.status_var.set(message)),
            )
            if found is None: raise ProtocolError("接收已停止，尚未取得完整记录头")
            raw_header, header = found
            archive=RecordArchive(output,name,header); archive.binary.seek(0); archive.binary.write(raw_header)
            derivative_errors: list[str] = []
            self._ui(lambda: self.status_var.set(
                f"记录头校验通过，共 {header.frame_count} 帧，正在接收..."))
            self.header=header; self.frames=[]; self.frame_indices=[]; self.missing_frames=[]; self._ui(lambda:self.progress.configure(maximum=max(1,header.frame_count),value=0))
            packet_reader = _FramePacketReader()
            index = 0
            while index < header.frame_count:
                packet = packet_reader.next(ser, self.stop_event, count)
                if packet is None:
                    self.missing_frames.extend(range(index, header.frame_count))
                    break
                packet_index, raw = packet
                if packet_index >= header.frame_count:
                    continue
                if packet_index < index:
                    continue  # 当前帧的另一份副本
                if packet_index > index:
                    self.missing_frames.extend(range(index, packet_index))
                    index = packet_index
                try:
                    validate_frame(raw, header, index)
                except ProtocolError:
                    continue  # 等待同一帧的第二份副本，或扫描下一同步标记
                archive.append_raw(raw); self.frames.append(raw); self.frame_indices.append(index)
                elapsed=max(.001,time.monotonic()-started); rate=bytes_seen/elapsed
                if (index % 5) == 4 or index + 1 == header.frame_count:
                    self._ui(lambda i=index,rate=rate:self._progress(i+1,header.frame_count,rate))
                index += 1
            ser.close(); ser = None
            self._ui(lambda: self.status_var.set("原始帧已接收完成，正在后台生成 BMP 和 CSV..."))
            for frame_index, raw_frame in zip(self.frame_indices, self.frames):
                try:
                    archive.append_derivative(parse_frame(raw_frame, header, frame_index))
                except Exception as exc:
                    derivative_errors.append(f"第 {frame_index} 帧导出 BMP/CSV 失败：{exc}")
            archive.close("完成",len(self.frames), missing_frames=self.missing_frames); archive = None
            if derivative_errors:
                self._ui(lambda: self.status_var.set("接收完成，但部分 BMP/CSV 导出失败；record.bin 可正常回放"))
            self._ui(self._complete)
        except Exception as exc:
            message = str(exc)
            if archive is not None:
                archive.close("停止" if self.stop_event.is_set() else "失败", len(self.frames))
            if ser is not None:
                ser.close()
            self._ui(lambda message=message:self._failed(message))

    def _ui(self,fn) -> None: self.after(0,fn)
    def _progress(self,received:int,total:int,rate:float)->None:
        self.progress.configure(value=received); self.progress_var.set(f"{received} / {total} 帧  ·  {rate/1024:.1f} KiB/s  ·  CRC 正确 {received}，错误 0")
    def _complete(self)->None:
        self.receiving=False; self.start_btn.configure(state="normal"); self.stop_btn.configure(state="disabled")
        missing = "" if not self.missing_frames else f"；缺失 {len(self.missing_frames)} 帧：" + ",".join(str(i) for i in self.missing_frames[:12]) + ("..." if len(self.missing_frames) > 12 else "")
        self.status_var.set("接收完成，可开始逐帧回放" + missing); self.slider.configure(to=max(0,len(self.frames)-1))
        try:
            self._show(0)
        except Exception as exc:
            # 文件已落盘；即使显示层异常，也保留窗口和可读错误，供重新打开 record.bin。
            self.status_var.set(f"接收完成，但回放显示失败：{exc}")
    def _failed(self,msg:str)->None:
        self.receiving=False; self.start_btn.configure(state="normal"); self.stop_btn.configure(state="disabled"); self.status_var.set("接收失败："+msg)
    def _move(self,delta:int)->None:
        if self.frames:self._show((self.current+delta)%len(self.frames))
    def _slider_changed(self, value: str) -> None:
        if not self._updating_slider:
            self._show(int(float(value)), sync_slider=False)

    def _show(self,index:int, sync_slider: bool = True)->None:
        if not self.header or not self.frames:return
        self.current=max(0,min(index,len(self.frames)-1))
        if sync_slider:
            self._updating_slider = True
            try:
                self.slider.set(self.current)
            finally:
                self._updating_slider = False
        self._render()
    def _toggle_play(self)->None:
        self.playing=not self.playing; self.play_btn.configure(text="暂停" if self.playing else "播放")
        if self.playing:self._play_tick()
    def _play_tick(self)->None:
        if not self.playing:return
        self._move(1)
        try:
            speed = float(self.play_speed_var.get().rstrip("x"))
        except (TypeError, ValueError):
            speed = 1.0
        speed = max(0.25, min(8.0, speed))
        # 与主界面 PVC 播放的 1x 基准保持一致（80ms/帧），速率倍率仍可调。
        base_ms = 80
        self.after(max(10, round(base_ms / speed)), self._play_tick)
    def _render(self)->None:
        if not self.header or not self.frames:return
        frame_index = self.frame_indices[self.current] if self.current < len(self.frame_indices) else self.current
        frame=parse_frame(self.frames[self.current],self.header,frame_index); image=frame.image; w,h=self.header.width,self.header.height
        overlays=[]
        def point(x,y,color):
            if self.rotate_var.get():x,y=w-1-x,h-1-y
            overlays.append((x,y,color))
        if self.left_var.get(): [point(x,y,(255,70,70)) for y,x in enumerate(frame.left)]
        if self.right_var.get(): [point(x,y,(70,130,255)) for y,x in enumerate(frame.right)]
        if self.center_var.get(): [point(x,y,(70,230,110)) for y,x in enumerate(frame.center)]
        row=max(0,min(h-1,frame.runtime.aim_row-1)); [point(x,row,(255,215,0)) for x in range(w)]
        if self.rotate_var.get():image=[r[::-1] for r in image[::-1]]
        photo=tk.PhotoImage(data=gray_to_ppm(image,overlays),format="PPM"); cw=max(1,self.canvas.winfo_width()); ch=max(1,self.canvas.winfo_height()); scale=max(1,min(cw//w,ch//h)); self.photo=photo.zoom(scale,scale); self.canvas.delete("all"); self.canvas.create_image((cw-w*scale)//2,(ch-h*scale)//2,image=self.photo,anchor="nw")
        r=frame.runtime; diag_txt={0:'无',1:'左有效',2:'右有效',3:'左无效',4:'右无效'}.get(r.diag_state, f'未知({r.diag_state})'); self.frame_var.set(f"原始第 {frame.index+1} 帧 · 已保存 {self.current+1} / {len(self.frames)} · {frame.timestamp_ms} ms"); self.metrics_var.set(f"偏差: {r.deviation}\n电机: L {r.motor_left} / R {r.motor_right}\n道路: {('短直','长直','小减','大减','弯道','S弯')[r.road_type] if r.road_type<6 else r.road_type}\nOtsu: {r.otsu_threshold} · 目标行: {r.aim_row}\n十字: {r.cross_active} · 有效: {r.line_valid}\n斜入: {diag_txt}\nPD: {r.pd_output:.1f} · Gyro: {r.gyro_output:.1f}\nLockRow: {r.lock_row:.1f} · gyroZ: {r.gyro_z:.2f}")
