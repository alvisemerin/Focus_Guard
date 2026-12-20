@echo off
rem FocusGuard launcher (Windows) - Copyright (c) 2026 Alvis Emerin Jobi, MIT License
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Not installed yet. Double-click install.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 pause
