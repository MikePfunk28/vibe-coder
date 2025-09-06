@echo off
echo ========================================
echo   AI IDE - Advanced AI-Powered Development Environment
echo ========================================
echo.
echo Starting AI IDE...
echo Using pre-built VS Code OSS with AI IDE branding
echo.
cd /d "%~dp0\vscode-oss-working"
echo Launching AI IDE...
echo.
start "" "AI-IDE.exe"
echo.
echo AI IDE launched successfully!
echo.
echo Next steps:
echo 1. Install AI extensions from the extensions marketplace
echo 2. Configure AI backend services in the settings
echo 3. Connect to your preferred AI models (OpenAI, Claude, Ollama, etc.)
echo.
pause