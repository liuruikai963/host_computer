"""Small serial terminal for checking MCU UART links."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk


COMMON_BAUDS = ("9600", "19200", "38400", "57600", "115200", "230400", "460800", "921600")


class SerialAssistantWindow(tk.Toplevel):
    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.title("串口助手")
        self.geometry("880x600")
        self.minsize(650, 440)
        self.stop_event = threading.Event()
        self.serial_port = None
        self.serial_lock = threading.Lock()
        self.port_var = tk.StringVar()
        self.baud_var = tk.StringVar(value="115200")
        self.tx_var = tk.StringVar()
        self.newline_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="选择串口、波特率后点击开始；默认发送不附加换行。")
        self._build()
        self._refresh_ports()
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _build(self) -> None:
        top = ttk.Frame(self, padding=14)
        top.pack(fill="x")
        ttk.Label(top, text="串口助手", font=("Microsoft YaHei UI", 16, "bold")).grid(row=0, column=0, sticky="w")
        form = ttk.Frame(top)
        form.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        ttk.Label(form, text="串口").grid(row=0, column=0)
        self.port_combo = ttk.Combobox(form, textvariable=self.port_var, width=12, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=5)
        ttk.Button(form, text="刷新", command=self._refresh_ports).grid(row=0, column=2, padx=(0, 12))
        ttk.Label(form, text="波特率").grid(row=0, column=3)
        ttk.Combobox(form, textvariable=self.baud_var, values=COMMON_BAUDS, width=11, state="readonly").grid(row=0, column=4, padx=5)
        self.start_button = ttk.Button(form, text="开始", command=self._start)
        self.start_button.grid(row=0, column=5, padx=(12, 5))
        self.stop_button = ttk.Button(form, text="停止", command=self._stop, state="disabled")
        self.stop_button.grid(row=0, column=6)
        ttk.Label(top, textvariable=self.status_var, foreground="#40535c").grid(row=2, column=0, sticky="w", pady=(10, 0))

        body = ttk.Frame(self, padding=(14, 0, 14, 14))
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="接收").pack(anchor="w")
        rx_shell = ttk.Frame(body)
        rx_shell.pack(fill="both", expand=True, pady=(4, 10))
        self.rx_text = tk.Text(rx_shell, height=18, wrap="word", state="disabled", font=("Consolas", 10))
        rx_scroll = ttk.Scrollbar(rx_shell, orient="vertical", command=self.rx_text.yview)
        self.rx_text.configure(yscrollcommand=rx_scroll.set)
        self.rx_text.pack(side="left", fill="both", expand=True)
        rx_scroll.pack(side="right", fill="y")

        send_row = ttk.Frame(body)
        send_row.pack(fill="x")
        ttk.Label(send_row, text="发送").pack(side="left")
        entry = ttk.Entry(send_row, textvariable=self.tx_var)
        entry.pack(side="left", fill="x", expand=True, padx=6)
        entry.bind("<Return>", lambda _event: self._send())
        ttk.Checkbutton(send_row, text="附加 CRLF", variable=self.newline_var).pack(side="left", padx=(0, 8))
        ttk.Button(send_row, text="发送", command=self._send).pack(side="left")
        ttk.Button(send_row, text="清空接收", command=self._clear_rx).pack(side="left", padx=(6, 0))

    def _refresh_ports(self) -> None:
        try:
            from serial.tools import list_ports
        except ImportError:
            self.status_var.set("缺少 pyserial：请执行 pip install pyserial")
            return
        ports = [port.device for port in list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set("COM3" if "COM3" in ports else ports[0])

    def _start(self) -> None:
        if not self.port_var.get():
            messagebox.showwarning("缺少串口", "请选择要打开的 COM 口", parent=self)
            return
        self.stop_event.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        threading.Thread(target=self._receive_worker, args=(self.port_var.get(), int(self.baud_var.get())), daemon=True).start()

    def _receive_worker(self, port: str, baud: int) -> None:
        try:
            import serial
            with self.serial_lock:
                self.serial_port = serial.Serial(port, baud, timeout=0.2, write_timeout=1.0, xonxoff=False, rtscts=False, dsrdtr=False)
                self.serial_port.reset_input_buffer()
            self._ui(lambda: self.status_var.set(f"{port} 已打开 @ {baud}"))
            while not self.stop_event.is_set():
                with self.serial_lock:
                    data = self.serial_port.read(256) if self.serial_port is not None else b""
                if data:
                    self._ui(lambda data=data: self._append_rx(data))
        except Exception as exc:
            message = str(exc)
            self._ui(lambda: self.status_var.set(f"串口错误：{message}"))
        finally:
            with self.serial_lock:
                if self.serial_port is not None:
                    self.serial_port.close()
                    self.serial_port = None
            self._ui(self._stopped)

    def _send(self) -> None:
        text = self.tx_var.get()
        if self.newline_var.get():
            text += "\r\n"
        if not text:
            return
        try:
            with self.serial_lock:
                if self.serial_port is None:
                    raise RuntimeError("请先开始串口")
                self.serial_port.write(text.encode("ascii", errors="replace"))
                self.serial_port.flush()
            self.status_var.set(f"已发送 {len(text)} 字节")
        except Exception as exc:
            self.status_var.set(f"发送失败：{exc}")

    def _append_rx(self, data: bytes) -> None:
        text = data.decode("ascii", errors="replace")
        self.rx_text.configure(state="normal")
        self.rx_text.insert("end", text)
        self.rx_text.see("end")
        self.rx_text.configure(state="disabled")

    def _clear_rx(self) -> None:
        self.rx_text.configure(state="normal")
        self.rx_text.delete("1.0", "end")
        self.rx_text.configure(state="disabled")

    def _stop(self) -> None:
        self.stop_event.set()
        self.status_var.set("已停止")

    def _stopped(self) -> None:
        if self.winfo_exists():
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")

    def _ui(self, callback) -> None:
        if self.winfo_exists():
            self.after(0, callback)

    def _close(self) -> None:
        self.stop_event.set()
        self.destroy()
