@echo off
rem Double-click to start Backtest Lab and open it in your browser.
rem Closing this window stops the site.

cd /d "%~dp0"
set URL=http://localhost:8501
title Backtest Lab - close this window to stop

rem If it is already running, just open the browser
curl -s %URL%/_stcore/health >nul 2>nul
if %errorlevel%==0 (
  start "" %URL%
  exit /b
)

rem Find Python
set PY=
where py >nul 2>nul && set PY=py
if not defined PY (
  where python >nul 2>nul && set PY=python
)
if not defined PY (
  echo Python is not installed. Install it from python.org
  echo and check "Add python.exe to PATH" during setup.
  pause
  exit /b 1
)

rem First run: install required libraries
%PY% -c "import streamlit, yfinance, plotly" >nul 2>nul
if errorlevel 1 (
  echo First run: installing required libraries, this takes 1-2 minutes...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Installation failed. Check the error message above.
    pause
    exit /b 1
  )
)

rem Skip Streamlit's first-run email question
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  > "%USERPROFILE%\.streamlit\credentials.toml" (
    echo [general]
    echo email = ""
  )
)

echo.
echo Opening Backtest Lab: %URL%
echo Closing this window stops the site.
echo.
%PY% -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
