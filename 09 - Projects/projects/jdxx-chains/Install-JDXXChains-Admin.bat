@echo off
REM JDXX Chains VST3 installer — RIGHT-CLICK this file and choose "Run as administrator".
REM Copies the staged bundle into the system VST3 folder that your DAW scans.

setlocal
set "SRC=%~dp0JDXX Chains.vst3"
if not exist "%SRC%" set "SRC=%~dp0Release\JDXX Chains.vst3"
set "DEST=C:\Program Files\Common Files\VST3\JDXX Chains.vst3"

echo Installing JDXX Chains VST3...
echo   From: %SRC%
echo   To:   %DEST%
echo.

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Not running as administrator.
    echo Right-click Install-JDXXChains-Admin.bat and choose "Run as administrator".
    pause
    exit /b 1
)

if not exist "%SRC%" (
    echo ERROR: Could not find "%SRC%"
    pause
    exit /b 1
)

robocopy "%SRC%" "%DEST%" /MIR /NFL /NDL /NJH /NJS
if %errorlevel% geq 8 (
    echo ERROR: Copy failed with code %errorlevel%.
    pause
    exit /b 1
)

echo.
echo SUCCESS: JDXX Chains.vst3 installed.
echo Next: restart your DAW (or rescan VST3 plugins) to load "JDXX Chains".
pause
endlocal
