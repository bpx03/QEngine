@echo off
rem qetop: live terminal monitor of the running QEngine server (monitoring port 9393).
rem Keys: l = language, Ctrl+R = reset stats, q = quit.  Usage: qetop [--lang pl] [--url http://127.0.0.1:9393]
set PYTHONUTF8=1
"%~dp0python\python.exe" "%~dp0server\qetop.py" --url http://127.0.0.1:9393 %*
