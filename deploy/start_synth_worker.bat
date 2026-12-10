@echo off
rem Starts the AI-synthesis worker on this PC (the MSI) and restarts it if it stops.
rem Once: setx SYNTH_WORKER_TOKEN "the-token-set-on-Railway", then open a new window.
set SYNTH_SERVER=https://terminal.brahmanda.com.au
set SYNTH_MODEL=qwen2.5:7b-instruct
rem Optional: your own model for one task (empty = use SYNTH_MODEL), e.g. set SYNTH_NOTE_MODEL=brahmanda-causal
set SYNTH_NOTE_MODEL=
set SYNTH_CHAT_MODEL=
cd /d "%~dp0"
if "%SYNTH_WORKER_TOKEN%"=="" (
  echo SYNTH_WORKER_TOKEN is not set. Run:  setx SYNTH_WORKER_TOKEN "your-token"  then open a new window.
  pause
  exit /b 1
)
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% synth_worker.py --check
if errorlevel 1 (
  echo Fix the items marked above, then run this again.
  pause
  exit /b 1
)
:loop
%PY% synth_worker.py
echo The worker stopped. Restarting in 10 seconds - close this window to stop it for good.
timeout /t 10 /nobreak >nul
goto loop
