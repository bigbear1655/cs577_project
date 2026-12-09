@echo off
rem Handheld gripper simulator: local web server + Chrome/Edge (Web Serial)
cd /d "%~dp0"
python tools\serve.py %*
if errorlevel 1 pause
