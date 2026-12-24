@echo off
setlocal
cd /d "%~dp0"

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
    goto :done
)

where powershell >nul 2>nul
if %ERRORLEVEL%==0 (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
    goto :done
)

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py %*
) else (
    python app.py %*
)

:done
set "EXIT_CODE=%ERRORLEVEL%"
if NOT "%EXIT_CODE%"=="0" (
    echo.
    echo [Error] Audio Dataset Studio exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
