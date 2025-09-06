# AI IDE Complete Setup Script
# This script sets up the complete AI IDE with VS Code OSS as the foundation

param(
    [switch]$SkipBuild,
    [switch]$SkipExtensions,
    [switch]$SkipBackend,
    [switch]$SkipBranding
)

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AI IDE - Complete Setup" -ForegroundColor Cyan
Write-Host "  VS Code OSS Fork with AI Enhancements" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$ErrorActionPreference = "Stop"

# Check if we're in the right directory
if (-not (Test-Path "ai-ide")) {
    Write-Host "❌ Please run this script from the project root directory" -ForegroundColor Red
    exit 1
}

Set-Location "ai-ide"

# Step 1: Setup VS Code OSS Foundation
Write-Host "🚀 Step 1: Setting up VS Code OSS Foundation..." -ForegroundColor Green

if (-not $SkipBuild) {
    # Check if code-oss directory exists
    if (-not (Test-Path "code-oss")) {
        Write-Host "📥 Cloning VS Code OSS repository..." -ForegroundColor Yellow
        & "GET-REAL-VSCODE-OSS.ps1"
    } else {
        Write-Host "✅ VS Code OSS already present" -ForegroundColor Green
    }

    # Setup Code OSS
    Write-Host "🔧 Configuring VS Code OSS for AI IDE..." -ForegroundColor Yellow
    if (Test-Path "setup-code-oss.js") {
        node setup-code-oss.js
    } else {
        Write-Host "⚠️  setup-code-oss.js not found, skipping configuration" -ForegroundColor Yellow
    }
}

# Step 2: Build AI IDE
Write-Host "🔨 Step 2: Building AI IDE..." -ForegroundColor Green

if (-not $SkipBuild) {
    if (Test-Path "build-ai-ide.js") {
        Write-Host "🏗️  Building AI IDE with VS Code OSS foundation..." -ForegroundColor Yellow
        node build-ai-ide.js
    } else {
        Write-Host "⚠️  build-ai-ide.js not found, skipping build" -ForegroundColor Yellow
    }
}

# Step 3: Install Extensions
Write-Host "🔌 Step 3: Installing AI Extensions..." -ForegroundColor Green

if (-not $SkipExtensions) {
    if (Test-Path "INSTALL-ALL-EXTENSIONS.ps1") {
        Write-Host "📥 Installing all AI extensions..." -ForegroundColor Yellow
        & ".\INSTALL-ALL-EXTENSIONS.ps1"
    } else {
        Write-Host "⚠️  INSTALL-ALL-EXTENSIONS.ps1 not found, skipping extension installation" -ForegroundColor Yellow
    }
}

# Step 4: Setup Backend
Write-Host "🐍 Step 4: Setting up AI Backend..." -ForegroundColor Green

if (-not $SkipBackend) {
    if (Test-Path "backend") {
        Write-Host "🔧 Setting up Python backend..." -ForegroundColor Yellow
        Set-Location "backend"

        # Create virtual environment if it doesn't exist
        if (-not (Test-Path "venv")) {
            Write-Host "🐍 Creating Python virtual environment..." -ForegroundColor Yellow
            python -m venv venv
        }

        # Activate and install dependencies
        Write-Host "📥 Installing Python dependencies..." -ForegroundColor Yellow
        & "venv/Scripts/Activate.ps1"
        if (Test-Path "requirements.txt") {
            pip install -r requirements.txt
        }

        Set-Location ".."
    } else {
        Write-Host "⚠️  Backend directory not found, skipping backend setup" -ForegroundColor Yellow
    }
}

# Step 5: Apply Branding
Write-Host "🎨 Step 5: Applying AI IDE Branding..." -ForegroundColor Green

if (-not $SkipBranding) {
    if (Test-Path "APPLY-AI-IDE-BRANDING.ps1") {
        Write-Host "🖌️  Applying AI IDE branding to VSCode OSS..." -ForegroundColor Yellow
        & ".\APPLY-AI-IDE-BRANDING.ps1"
    } else {
        Write-Host "⚠️  APPLY-AI-IDE-BRANDING.ps1 not found, skipping branding" -ForegroundColor Yellow
    }
}

# Step 6: Create Launch Scripts
Write-Host "🎯 Step 6: Creating Launch Scripts..." -ForegroundColor Green

# Create a simple launch script
$launchScript = @'
@echo off
echo ========================================
echo   AI IDE - VS Code OSS with AI Features
echo ========================================
echo.

cd /d "%~dp0"

REM Start AI Backend
echo 🤖 Starting AI Backend...
start "AI Backend" /min cmd /c "cd backend && venv\Scripts\Activate.ps1 && python main.py"

REM Wait a moment for backend to start
timeout /t 3 /nobreak >nul

REM Launch AI IDE
echo 🚀 Launching AI IDE...
cd ai-ide-build
call scripts\code.bat %*

echo.
echo ✅ AI IDE is now running!
echo    - AI Backend: http://localhost:8000
echo    - Ollama: http://localhost:11434 (if installed)
'@

$launchScript | Out-File -FilePath "LAUNCH-AI-IDE.bat" -Encoding UTF8

# Create PowerShell launch script
$psLaunchScript = @'
# AI IDE Launch Script
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AI IDE - VS Code OSS with AI Features" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Start AI Backend
Write-Host "🤖 Starting AI Backend..." -ForegroundColor Yellow
Start-Process -FilePath "powershell" -ArgumentList "-Command", "cd backend; venv/Scripts/Activate.ps1; python main.py" -WindowStyle Minimized

# Wait a moment for backend to start
Start-Sleep 3

# Launch AI IDE
Write-Host "🚀 Launching AI IDE..." -ForegroundColor Yellow
Set-Location "ai-ide-build"
& "scripts/code.bat"

Write-Host ""
Write-Host "✅ AI IDE is now running!" -ForegroundColor Green
Write-Host "   - AI Backend: http://localhost:8000" -ForegroundColor White
Write-Host "   - Ollama: http://localhost:11434 (if installed)" -ForegroundColor White
'@

$psLaunchScript | Out-File -FilePath "LAUNCH-AI-IDE.ps1" -Encoding UTF8

Write-Host "✅ Launch scripts created!" -ForegroundColor Green

# Step 7: Display Setup Summary
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AI IDE Setup Complete!" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "✅ Your AI IDE is now ready!" -ForegroundColor Green
Write-Host ""
Write-Host "📁 Project Structure:" -ForegroundColor Yellow
Write-Host "   • code-oss/         - VS Code OSS source code" -ForegroundColor White
Write-Host "   • ai-ide-build/     - Built AI IDE with VS Code OSS foundation" -ForegroundColor White
Write-Host "   • extensions/       - AI extensions" -ForegroundColor White
Write-Host "   • backend/          - AI backend services" -ForegroundColor White
Write-Host ""
Write-Host "🎮 To launch AI IDE:" -ForegroundColor Yellow
Write-Host "   • Run LAUNCH-AI-IDE.bat (Windows)" -ForegroundColor White
Write-Host "   • Run LAUNCH-AI-IDE.ps1 (PowerShell)" -ForegroundColor White
Write-Host ""
Write-Host "🔧 To develop AI IDE:" -ForegroundColor Yellow
Write-Host "   • cd ai-ide-build" -ForegroundColor White
Write-Host "   • yarn watch (to watch for changes)" -ForegroundColor White
Write-Host "   • yarn electron (to run the IDE)" -ForegroundColor White
Write-Host ""
Write-Host "🚀 Key Features:" -ForegroundColor Yellow
Write-Host "   • Complete VS Code OSS foundation" -ForegroundColor White
Write-Host "   • Integrated AI assistant" -ForegroundColor White
Write-Host "   • Multi-model AI support" -ForegroundColor White
Write-Host "   • Local model support via Ollama" -ForegroundColor White
Write-Host "   • Web search and documentation access" -ForegroundColor White
Write-Host "   • Advanced code analysis" -ForegroundColor White
Write-Host "   • Custom branding and identity" -ForegroundColor White
Write-Host ""
Write-Host "Happy coding with AI! 🤖" -ForegroundColor Green