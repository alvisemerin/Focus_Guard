@echo off
rem FocusGuard one-click installer for Windows 10/11 (64-bit).
rem Copyright (c) 2026 Alvis Emerin Jobi - MIT License.
rem Installs uv, a private Python 3.12 and all packages into .venv. Your own Python is not touched.
setlocal
cd /d "%~dp0"
echo FocusGuard installer - Copyright (c) 2026 Alvis Emerin Jobi (MIT License)
echo.
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
  echo [1/3] Installing uv...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo [error] Could not install uv. Check your internet connection, then run this file again.
  pause & exit /b 1
)
echo [2/3] Creating private Python 3.12 environment...
uv venv --python 3.12 --allow-existing .venv
if errorlevel 1 ( echo [error] Could not create the environment. & pause & exit /b 1 )
echo [3/3] Installing packages (about 400 MB, one time)...
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 ( echo [error] Package installation failed. Run install.bat again. & pause & exit /b 1 )
echo.
".venv\Scripts\python.exe" main.py --check
echo.
echo Done!  Start FocusGuard by double-clicking  run.bat
echo If the app complains about a missing DLL, install the "Microsoft Visual C++ Redistributable (x64)" and retry.
pause
