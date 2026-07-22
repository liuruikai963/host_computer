@echo off
chcp 65001 >nul
cd /d "D:\MRS\host_computer"

echo.
echo ============================================
echo   SD 卡图像下载
echo   UART8 C4/C5 @ 921600
echo ============================================
echo.
echo 检查依赖...
pip install pyserial -q 2>nul
if %errorlevel% neq 0 (
    echo 正在安装 pyserial...
    pip install pyserial
)
echo.
python scripts\sd_download_receiver.py
pause
