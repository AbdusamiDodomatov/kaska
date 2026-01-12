@echo off
echo ===========================================
echo       KASKA SYSTEM LAUNCHER (Windows)
echo ===========================================

echo [1] Checking for Python 3.11...
py -3.11 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python 3.11 not found via 'py' launcher! 
    echo Trying direct 'python' command...
    python --version 2>nul | findstr /R "3.11" >nul
    if %errorlevel% neq 0 (
        echo ❌ Python 3.11 still not found. Please install it and check 'Add to PATH'.
        pause
        exit /b
    ) else (
        set PYTHON_CMD=python
    )
) else (
    set PYTHON_CMD=py -3.11
)

echo ✅ Found Python: %PYTHON_CMD%

echo [2] Creating Virtual Environment...
if not exist venv (
    %PYTHON_CMD% -m venv venv
    echo ✅ Venv created.
) else (
    echo ✅ Venv exists.
)

echo [3] Installing Requirements...
call venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ❌ Installation failed. Retrying without version locks...
    pip install numpy opencv-python torch torchaudio ultralytics insightface tqdm pyaudio google-genai python-dotenv roboflow scipy
    if %errorlevel% neq 0 (
         echo ❌ CRITICAL: Dependencies still failed.
         pause
         exit /b
    )
)

echo [4] Starting Camera...
python kaska.py

pause
