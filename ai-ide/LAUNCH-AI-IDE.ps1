# AI IDE Launch Script
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AI IDE - VS Code OSS with AI Features" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Try to launch the AI IDE
if (Test-Path "ai-ide-build/scripts/code.bat") {
    Write-Host "🚀 Launching AI IDE..." -ForegroundColor Yellow
    Set-Location "ai-ide-build"
    & "scripts/code.bat"
} else {
    Write-Host "❌ VSCode startup script not found" -ForegroundColor Red
    Write-Host "Please make sure ai-ide-build directory is properly set up" -ForegroundColor White
    Write-Host ""
    Write-Host "You can try:" -ForegroundColor Yellow
    Write-Host "1. Running SETUP-AI-IDE.ps1 first" -ForegroundColor White
    Write-Host "2. Checking if ai-ide-build directory exists" -ForegroundColor White
    exit 1
}

Write-Host ""
Write-Host "✅ AI IDE should now be running!" -ForegroundColor Green
Write-Host "If it didn't start, please check the error messages above." -ForegroundColor White