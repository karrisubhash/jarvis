@echo off
cd /d "%~dp0"
Jarvis.exe --check
if not errorlevel 1 pause
