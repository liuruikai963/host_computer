"""Tkinter receive and replay window for MCU SD Record v1."""
from __future__ import annotations

import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from image_io import gray_to_ppm
from sd_record_protocol import FRAME_SIZE, HEADER_MAGIC, HEADER_SIZE, ProtocolError, RecordArchive, RecordFrame, parse_frame, parse_header


STATE_NAMES = ("READY", "REC", "FULL", "STOP", "LINE LOST", "TIMEOUT", "ERROR")


def _read_exact(ser, length: int, stop: threading.Event, progress) -> bytes | None:
    data = bytearray()
    while len(data) < length and not stop.is_set():
        part = ser.read(min(4096, length - len(data)))
        if not part:
            continue
        data.extend(part); progress(len(part))
    return bytes(data) if len(data) == length else None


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
            tail = _read_exact(ser, HEADER_SIZE - len(HEADER_MAGIC), stop, progress)
            if tail is None:
                return None
            raw = HEADER_MAGIC + tail
            try:
                return raw, parse_header(raw)
            except ProtocolError as exc:
                status(f"发现 SRUN 但记录头无效：{exc}；请重新按 Playback")
                matched = 0
        else:
            # 当前字节也可能是下一段 Magic 的首字节。
            matched = 1 if byte[0] == HEADER_MAGIC[0] else 0
    return None


class SDRecordWindow(tk.Toplevel):
    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.title("SD 记录接收与回放")
        self.geometry("1160x760"); self.minsize(900, 620)
        self.configure(bg="#edf0f1")
        self.stop_event = threading.Event(); self.receiving = False
        self.header = None; self.frames: list[bytes] = []; self.current = 0; self.playing = False; self.photo = None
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
        ttk.Label(top, text="UART3 B10/B11 · 640000 · 接收后可逐帧核验与回放").grid(row=1, column=0, sticky="w", pady=(2, 8))
        form = ttk.Frame(top); form.grid(row=2, column=0, sticky="ew"); form.columnconfigure(7, weight=1)
        ttk.Label(form, text="串口").grid(row=0,column=0,sticky="w"); self.port_combo=ttk.Combobox(form,textvariable=self.port_var,width=12,state="readonly"); self.port_combo.grid(row=0,column=1,padx=4)
        ttk.Button(form,text="刷新",command=self._refresh_ports).grid(row=0,column=2,padx=(0,12))
        ttk.Label(form,text="波特率").grid(row=0,column=3); ttk.Combobox(form,textvariable=self.baud_var,values=("115200", "460800", "640000", "921600"),width=10,state="normal").grid(row=0,column=4,padx=4)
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
            if len(raw) < expected:
                raise ProtocolError(f"文件不完整：需要 {expected} 字节，实际 {len(raw)} 字节")
            frames = []
            for index in range(header.frame_count):
                start = HEADER_SIZE + index * FRAME_SIZE
                frame = raw[start:start + FRAME_SIZE]
                parse_frame(frame, header, index)
                frames.append(frame)
            self.header, self.frames = header, frames
            self.progress.configure(maximum=max(1, header.frame_count), value=header.frame_count)
            self.progress_var.set(f"已打开 {header.frame_count} 帧本地记录 · CRC 全部校验通过")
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
            ser=serial.Serial(port,baud,timeout=0.5)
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
            self._ui(lambda: self.status_var.set(
                f"记录头校验通过，共 {header.frame_count} 帧，正在接收..."))
            self.header=header; self.frames=[]; self._ui(lambda:self.progress.configure(maximum=max(1,header.frame_count),value=0))
            for index in range(header.frame_count):
                raw=_read_exact(ser,FRAME_SIZE,self.stop_event,count)
                if raw is None: raise ProtocolError(f"接收在第 {index} 帧中断")
                frame=parse_frame(raw,header,index); archive.append(raw,frame); self.frames.append(raw)
                elapsed=max(.001,time.monotonic()-started); rate=bytes_seen/elapsed
                self._ui(lambda i=index,rate=rate:self._progress(i+1,header.frame_count,rate))
            archive.close("完成",len(self.frames)); archive = None; ser.close(); ser = None; self._ui(self._complete)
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
        self.receiving=False; self.start_btn.configure(state="normal"); self.stop_btn.configure(state="disabled"); self.status_var.set("接收完成，可开始逐帧回放"); self.slider.configure(to=max(0,len(self.frames)-1))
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
        base_ms = 1000 / max(1, self.header.fps if self.header else 50)
        self.after(max(10, round(base_ms / speed)), self._play_tick)
    def _render(self)->None:
        if not self.header or not self.frames:return
        frame=parse_frame(self.frames[self.current],self.header,self.current); image=frame.image; w,h=self.header.width,self.header.height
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
        r=frame.runtime; self.frame_var.set(f"第 {frame.index+1} / {len(self.frames)} 帧 · {frame.timestamp_ms} ms"); self.metrics_var.set(f"偏差: {r.deviation}\n电机: L {r.motor_left} / R {r.motor_right}\n道路: {('直道','短直','弯道')[r.road_type] if r.road_type<3 else r.road_type}\nOtsu: {r.otsu_threshold} · 目标行: {r.aim_row}\n十字: {r.cross_active} · 有效: {r.line_valid}\nPD: {r.pd_output:.1f} · Gyro: {r.gyro_output:.1f}\nSlope: {r.slope:.3f} · gyroZ: {r.gyro_z:.2f}")
