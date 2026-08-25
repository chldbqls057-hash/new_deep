@echo off
cd /d "%~dp0"
python app.py
if errorlevel 1 (
    echo.
    echo 오류가 발생했습니다. 위 메시지를 확인하세요.
    pause
)
