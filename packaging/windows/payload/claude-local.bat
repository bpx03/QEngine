@echo off
rem claude-local: Claude Code against the local QEngine (see launcher\claude-local.ps1 for the profiles).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\claude-local.ps1" %*
