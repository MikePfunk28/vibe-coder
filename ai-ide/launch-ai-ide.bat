@echo off
echo ========================================
echo   AI IDE - VS Code OSS with AI Features
echo ========================================
echo.

cd /d "%~dp0"

echo 🚀 Launching AI IDE...
echo Note: Make sure you have Node.js and Yarn installed
echo.

REM Try to launch the AI IDE
if exist "ai-ide-build\scripts\code.bat" (
    cd ai-ide-build
    call scripts\code.bat %*
) else (
    echo ❌ VSCode startup script not found
    echo Please make sure ai-ide-build directory is properly set up
    echo.
    echo You can try:
    echo 1. Running SETUP-AI-IDE.ps1 first
    echo 2. Checking if ai-ide-build directory exists
    pause
    exit /b 1
)

echo.
echo ✅ AI IDE should now be running!
echo If it didn't start, please check the error messages above.