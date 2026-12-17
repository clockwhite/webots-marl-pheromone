@echo off
REM Open Webots with the 3D view and run the final solution (P4 final, 2000-step limit, P7 rules).
REM Webots starts controllers with the "python" found in PATH. Explorer's PATH
REM may not contain Anaconda, so prepend it here before launching Webots.
cd /d "%~dp0"
set "PATH=D:\anaconda;D:\anaconda\Library\mingw-w64\bin;D:\anaconda\Library\usr\bin;D:\anaconda\Library\bin;D:\anaconda\Scripts;D:\anaconda\bin;D:\anaconda\condabin;%PATH%"

python -c "import torch" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] The "python" on PATH cannot import torch.
  echo Check the Anaconda path at the top of this file, or set Webots
  echo Preferences -^> Python command to D:\anaconda\python.exe
  pause
  exit /b 1
)

set NAV_MODE=eval
set NAV_MODEL_PATH=models/p4/final.pt
set NAV_GEODESIC=0
set NAV_MAX_STEPS=2000
set NAV_EVAL_EPISODES=3
set NAV_PARK_SLOTS=1
"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe" worlds\empty.wbt
