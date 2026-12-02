@echo off
cd /d "%~dp0"
Jarvis.exe --add-key
if not errorlevel 1 pause
