@echo off
cd /d "%~dp0"
Jarvis.exe --set-key
if not errorlevel 1 pause
