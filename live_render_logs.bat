@echo off
title OverTurbo Live Preview Render Console (VfB Stuttgart)
color 0A
echo ========================================================
echo   OverTurbo Live Preview Render Console (VfB Stuttgart)
echo ========================================================
powershell -Command "Get-Content -Path '%USERPROFILE%\.gemini\antigravity\brain\ee0bde23-1638-4d66-91fa-c474428dca68\.system_generated\tasks\task-1908.log' -Tail 40 -Wait"
pause
