@echo off
cd /d "%~dp0"

echo Stopping any previous KinectCapture/bridge instances...
taskkill /IM KinectCapture.exe /F >nul 2>&1

echo Starting Kinect capture...
start "KinectCapture" "%~dp0KinectCapture\bin\Debug\net48\KinectCapture.exe"

timeout /t 2 /nobreak >nul

echo Starting KinnectCAM GUI...
start "KinnectCAM GUI" "%~dp0run_gui.bat"

echo.
echo Both processes launched in separate windows.
echo Close this window whenever you like - it does not stop them.
