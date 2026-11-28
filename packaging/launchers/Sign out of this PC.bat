@echo off
cd /d "%~dp0"
Jarvis.exe --logout
if not errorlevel 1 pause
