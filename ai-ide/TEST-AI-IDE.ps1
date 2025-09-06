# AI IDE Test Script
# Verifies that the AI IDE is properly set up and working

Write-Host "========================================" -ForegroundColor Green
Write-Host "   AI IDE Verification Test" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""

# Check if required directories exist
Write-Host "Checking required directories..." -ForegroundColor Yellow

$requiredDirs = @(
    "vscode-oss-working",
    "vscode-oss-working\bin"
)

$allGood = $true

foreach ($dir in $requiredDirs) {
    if (Test-Path "$PSScriptRoot\$dir") {
        Write-Host "  ✅ $dir" -ForegroundColor Green
    } else {
        Write-Host "  ❌ $dir" -ForegroundColor Red
        $allGood = $false
    }
}

Write-Host ""

# Check if required files exist
Write-Host "Checking required files..." -ForegroundColor Yellow

$requiredFiles = @(
    "vscode-oss-working\AI-IDE.exe",
    "LAUNCH-WORKING-AI-IDE.ps1",
    "LAUNCH-WORKING-AI-IDE.bat"
)

foreach ($file in $requiredFiles) {
    if (Test-Path "$PSScriptRoot\$file") {
        Write-Host "  ✅ $file" -ForegroundColor Green
    } else {
        Write-Host "  ❌ $file" -ForegroundColor Red
        $allGood = $false
    }
}

Write-Host ""

# Check if branding has been applied
Write-Host "Checking AI IDE branding..." -ForegroundColor Yellow

$productJsonPath = "$PSScriptRoot\vscode-oss-working\resources\app\product.json"
if (Test-Path $productJsonPath) {
    $productJson = Get-Content $productJsonPath -Raw | ConvertFrom-Json
    if ($productJson.nameShort -eq "AI IDE") {
        Write-Host "  ✅ Product branded as AI IDE" -ForegroundColor Green
    } else {
        Write-Host "  ❌ Product not branded as AI IDE" -ForegroundColor Red
        $allGood = $false
    }
} else {
    Write-Host "  ❌ product.json not found" -ForegroundColor Red
    $allGood = $false
}

Write-Host ""

# Summary
if ($allGood) {
    Write-Host "🎉 All checks passed! Your AI IDE is ready to use." -ForegroundColor Green
    Write-Host ""
    Write-Host "To launch the AI IDE:" -ForegroundColor Yellow
    Write-Host "  PowerShell: .\LAUNCH-WORKING-AI-IDE.ps1" -ForegroundColor Cyan
    Write-Host "  Batch:      LAUNCH-WORKING-AI-IDE.bat" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Next steps:" -ForegroundColor Yellow
    Write-Host "1. Launch the AI IDE using one of the scripts above" -ForegroundColor Cyan
    Write-Host "2. Install AI extensions from the marketplace" -ForegroundColor Cyan
    Write-Host "3. Configure your AI models in the settings" -ForegroundColor Cyan
    Write-Host "4. Start coding with AI assistance!" -ForegroundColor Cyan
} else {
    Write-Host "❌ Some checks failed. Please review the missing components." -ForegroundColor Red
    Write-Host ""
    Write-Host "Troubleshooting tips:" -ForegroundColor Yellow
    Write-Host "1. Make sure you've run the branding script" -ForegroundColor Cyan
    Write-Host "2. Check that all required directories are present" -ForegroundColor Cyan
    Write-Host "3. Verify that the VS Code OSS build is properly branded" -ForegroundColor Cyan
}