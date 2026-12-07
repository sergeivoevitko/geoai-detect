@echo off
setlocal enabledelayedexpansion
REM One-time setup of GeoAI Detect on Windows.
REM Creates its own environment (.venv) in this folder; the Python used to create it is not changed.
REM
REM   install.bat                         find Python automatically
REM   install.bat "C:\path\to\python.exe"   use this Python (e.g. a clone of the ArcGIS Pro env)
cd /d "%~dp0"
set "PY="

REM 1. a Python given on the command line or in GEOAI_BASE_PYTHON
if not "%~1"=="" if exist "%~1" set "PY="%~1""
if not defined PY if defined GEOAI_BASE_PYTHON if exist "%GEOAI_BASE_PYTHON%" set "PY="%GEOAI_BASE_PYTHON%""

REM 2. Python from python.org
if not defined PY (py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12")
if not defined PY (py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11")
if not defined PY (python -c "import sys; assert (3,10)<=sys.version_info[:2]<=(3,13)" >nul 2>&1 && set "PY=python")

REM 3. ArcGIS Pro's Python: cloned environments first, then the default one
if not defined PY (
  for /d %%E in ("%LOCALAPPDATA%\ESRI\conda\envs\*") do (
    if not defined PY if exist "%%~E\python.exe" set "PY="%%~E\python.exe""
  )
)
if not defined PY if exist "%ProgramFiles%\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe" set "PY="%ProgramFiles%\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe""

if not defined PY (
  echo No suitable Python was found.
  echo Either install Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
  echo or run:  install.bat "C:\path\to\python.exe"
  pause & exit /b 1
)
%PY% -c "import sys; assert (3,10)<=sys.version_info[:2]<=(3,13), sys.version" >nul 2>&1
if errorlevel 1 (echo %PY% is not Python 3.10 - 3.13. & pause & exit /b 1)
echo Using %PY%
%PY% -c "import sys; print(sys.version)"

%PY% -m venv .venv
if not exist .venv\Scripts\python.exe (
  echo Could not create the environment with %PY%. Try Python 3.12 from python.org instead.
  pause & exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
REM NVIDIA GPU: install the GPU (CUDA) version of PyTorch first. Skip with:  set GEOAI_CPU_ONLY=1
set GPU=
if not defined GEOAI_CPU_ONLY (nvidia-smi -L >nul 2>&1 && set GPU=1)
if defined GPU (
  echo NVIDIA GPU found: installing PyTorch with CUDA support
  .venv\Scripts\python.exe -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
  if errorlevel 1 (
    .venv\Scripts\python.exe -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
  ) else (
    echo PyTorch with CUDA is already installed.
  )
  if errorlevel 1 (echo GPU PyTorch could not be installed; continuing with the CPU version.)
) else (
  echo No NVIDIA GPU found: using the CPU version of PyTorch
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (echo. & echo Installation failed. Send the messages above. & pause & exit /b 1)
echo.
echo Setup finished. Start the app with "GeoAI Detect.bat".
echo For ArcGIS Pro: add the toolbox "%~dp0arcgis\GeoAI Detect.pyt" (see arcgis\README.md).
.venv\Scripts\python.exe -c "import torch; print('PyTorch', torch.__version__, '- running on', 'GPU: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
echo The AI models (about 6 GB) download automatically the first time a detection runs.
pause
