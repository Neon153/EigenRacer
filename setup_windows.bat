@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo   EigenRacer - Einrichtung (Windows)
echo ============================================

where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo [!] Python nicht gefunden. Bitte Python 3.10 bis 3.13 von python.org installieren
  echo     und beim Setup "Add python.exe to PATH" anhaken.
  pause
  exit /b 1
)
%PY% --version

if not exist .venv\Scripts\python.exe (
  echo Erstelle virtuelle Umgebung .venv ...
  %PY% -m venv .venv
  if errorlevel 1 goto :fehler
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip

echo.
echo Installiere PyTorch mit CUDA (RTX 50xx braucht CUDA 12.8 oder neuer) ...
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo cu128 nicht verfuegbar - versuche CUDA 13.0 ...
  "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu130
  if errorlevel 1 goto :fehler
)
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fehler

echo.
echo Pruefe GPU und messe das Simulationstempo ...
"%VPY%" check_gpu.py
echo.
echo Fertig. Starten mit start_windows.bat
pause
exit /b 0

:fehler
echo.
echo [!] Installation fehlgeschlagen. Siehe Meldungen oben und docs\fehlersuche.md.
pause
exit /b 1
