@echo off
REM ===================================================================
REM  ComfyUI-Music-to-Video - dependency installer (Windows)
REM  Geekatplay Studio - Vladimir Chopine
REM
REM  Run this from inside the node folder. It uses, in this order:
REM    1. the python.exe you pass:   install.bat D:\path\to\python.exe
REM    2. the COMFYUI_PYTHON environment variable
REM    3. ComfyUI's embedded Python, or a comfyui-rocm python_env
REM    4. the system Python
REM ===================================================================
setlocal

set "PY=%~1"
if not defined PY set "PY=%COMFYUI_PYTHON%"
if not defined PY if exist "%~dp0..\..\..\python_embeded\python.exe" set "PY=%~dp0..\..\..\python_embeded\python.exe"
if not defined PY if exist "%~dp0..\..\python_env\python.exe" set "PY=%~dp0..\..\python_env\python.exe"
if not defined PY if exist "%~d0\rocm\comfyui\python_env\python.exe" set "PY=%~d0\rocm\comfyui\python_env\python.exe"
if not defined PY set "PY=python"
echo Installing with: %PY%

REM ComfyUI's launchers ignore packages in the per-user site-packages folder.
REM Ignore them here too, or pip calls something installed that ComfyUI cannot see.
set "PYTHONNOUSERSITE=1"

"%PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo  Installation FAILED - see the messages above.
    pause
    exit /b 1
)

"%PY%" -c "import sys, torch; sys.exit(0 if torch.version.cuda else 1)" >nul 2>nul
if errorlevel 1 (
    echo No NVIDIA build of torch found - skipping the CUDA packages.
) else (
    "%PY%" -m pip install -r "%~dp0requirements-cuda.txt"
)

echo.
echo -------------------------------------------------------------------
echo  ffmpeg check
echo -------------------------------------------------------------------
echo  ffmpeg joins the clips and muxes your song into the final video.
echo  ffprobe measures songs given as a file path.
where ffmpeg >nul 2>nul && (echo  ffmpeg  : FOUND) || (echo  ffmpeg  : NOT FOUND - get it from https://ffmpeg.org/download.html)
where ffprobe >nul 2>nul && (echo  ffprobe : FOUND) || (echo  ffprobe : NOT FOUND - ships with ffmpeg)

echo.
echo -------------------------------------------------------------------
echo  Done. Restart ComfyUI, then open one of the workflows in
echo  example_workflows\ - start with music_video_ALL_IN_ONE.json
echo -------------------------------------------------------------------
echo.
echo  Thank you for your support!  Star the project on GitHub and
echo  subscribe on YouTube: @geekatplay  @geekatplay-ru  @v-code-studio
echo.
pause
endlocal
