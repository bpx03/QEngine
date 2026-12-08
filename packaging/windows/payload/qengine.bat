@echo off
rem QEngine launcher: checks, config, start / stop of llama-swap (see launcher\qengine.ps1 for the commands).
rem A .bat wrapper, so it runs whatever the PowerShell script execution policy is.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\qengine.ps1" %*
