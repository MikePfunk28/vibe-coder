# AI IDE Launcher Script
# Launches the working VS Code OSS build with AI IDE branding

Write-Host "========================================" -ForegroundColor Green
Write-Host "   AI IDE - Advanced AI-Powered Development Environment" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""

Write-Host "Starting AI IDE..." -ForegroundColor Yellow
Write-Host "Using pre-built VS Code OSS with AI IDE branding" -ForegroundColor Cyan
Write-Host ""

# Navigate to the working VS Code OSS directory
Set-Location "$PSScriptRoot\vscode-oss-working"

# Launch VS Code OSS (now branded as AI IDE)
Write-Host "Launching AI IDE..." -ForegroundColor Yellow
Start-Process -FilePath ".\AI-IDE.exe" -ArgumentList "--verbose" -NoNewWindow

Write-Host ""
Write-Host "✅ AI IDE launched successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "1. Install AI extensions from the extensions marketplace" -ForegroundColor Cyan
Write-Host "2. Configure AI backend services in the settings" -ForegroundColor Cyan
Write-Host "3. Connect to your preferred AI models (OpenAI, Claude, Ollama, etc.)" -ForegroundColor Cyan
Write-Host ""

# Return to original directory
Set-Location $PSScriptRoot