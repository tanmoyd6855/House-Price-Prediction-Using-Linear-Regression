@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist "setup_nivasa.py" goto missing
if not exist "requirements.txt" goto missing
if not exist "scripts\start.py" goto missing
if exist ".nivasa\env\Scripts\python.exe" (
    ".nivasa\env\Scripts\python.exe" -I -c "import sys" >nul 2>&1
    if not errorlevel 1 goto automatic
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -I -c "import sys" >nul 2>&1
    if not errorlevel 1 goto existing
)
py -3 -I -c "import sys" >nul 2>&1
if not errorlevel 1 goto launcher
python -I -c "import sys" >nul 2>&1
if errorlevel 1 goto nopython
python -I setup_nivasa.py %*
goto done
:automatic
".nivasa\env\Scripts\python.exe" -I setup_nivasa.py %*
goto done
:existing
".venv\Scripts\python.exe" -I setup_nivasa.py %*
goto done
:launcher
py -3 -I setup_nivasa.py %*
:done
if errorlevel 1 goto fail
exit /b 0
:missing
echo Extract both repair files into the project folder beside requirements.txt.
goto fail
:nopython
echo Install 64-bit Python 3.12 from python.org, then run this file again.
:fail
echo The app did not start. Read the message above.
if /i "%~1"=="--check" exit /b 1
pause
exit /b 1
