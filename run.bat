@echo off
title HandCursor - Hand Gesture Cursor Control
cd /d "%~dp0"
rem The libraries are installed for Python 3.15; plain python may be another version.
py -3.15 -c "" >nul 2>&1
if errorlevel 1 (
    python main.py
) else (
    py -3.15 main.py
)
if not "%errorlevel%"=="0" (
    echo.
    echo HandCursor stopped or encountered an error.
    pause
)
