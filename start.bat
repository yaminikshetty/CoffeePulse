@echo off
echo ============================================
echo   CoffeePulse AI - Market Intelligence
echo ============================================
echo.

cd /d "%~dp0"

echo [1/3] Checking Python environment...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+
    pause & exit /b 1
)

echo [2/3] Installing dependencies...
pip install -r requirements.txt --quiet

echo [3/3] Starting Flask backend on http://localhost:5000 ...
cd backend
start "CoffeePulse Backend" python app.py

echo.
echo Backend starting (takes ~30s to load ML models)...
timeout /t 3 /nobreak >nul

echo Opening dashboard in browser...
cd ..\frontend
start "" index.html

echo.
echo ✅ CoffeePulse AI is running!
echo    Backend API : http://localhost:5000/api/health
echo    Dashboard   : frontend/index.html
echo.
pause
