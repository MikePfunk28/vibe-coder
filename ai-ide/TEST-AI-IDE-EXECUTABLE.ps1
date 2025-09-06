# AI IDE Executable Test Script
# Verifies that the AI IDE executable has been properly renamed

Write-Host "========================================" -ForegroundColor Green
Write-Host "   AI IDE Executable Verification Test" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""

# Check if required executable exists
Write-Host "Checking for AI-IDE.exe..." -ForegroundColor Yellow

$exePath = "$PSScriptRoot\vscode-oss-working\AI-IDE.exe"
if (Test-Path $exePath) {
    Write-Host "  ✅ AI-IDE.exe found" -ForegroundColor Green
    $exeInfo = Get-Item $exePath
    Write-Host "     Size: $($exeInfo.Length) bytes" -ForegroundColor Cyan
    Write-Host "     Modified: $($exeInfo.LastWriteTime)" -ForegroundColor Cyan
} else {
    Write-Host "  ❌ AI-IDE.exe not found" -ForegroundColor Red
    exit 1
}

Write-Host ""

# Check if old Code.exe no longer exists
Write-Host "Checking that Code.exe no longer exists..." -ForegroundColor Yellow

$oldExePath = "$PSScriptRoot\vscode-oss-working\Code.exe"
if (Test-Path $oldExePath) {
    Write-Host "  ❌ Code.exe still exists (should have been renamed)" -ForegroundColor Red
} else {
    Write-Host "  ✅ Code.exe no longer exists" -ForegroundColor Green
}

Write-Host ""

# Check launcher scripts
Write-Host "Checking launcher scripts..." -ForegroundColor Yellow

$ps1Launcher = "$PSScriptRoot\LAUNCH-WORKING-AI-IDE.ps1"
$batLauncher = "$PSScriptRoot\LAUNCH-WORKING-AI-IDE.bat"
$cmdScript = "$PSScriptRoot\vscode-oss-working\bin\code.cmd"

$launchers = @(
    @{Path = $ps1Launcher; Name = "PowerShell Launcher"},
    @{Path = $batLauncher; Name = "Batch Launcher"},
    @{Path = $cmdScript; Name = "CMD Script"}
)

$allGood = $true
foreach ($launcher in $launchers) {
    if (Test-Path $launcher.Path) {
        Write-Host "  ✅ $($launcher.Name)" -ForegroundColor Green
    } else {
        Write-Host "  ❌ $($launcher.Name)" -ForegroundColor Red
        $allGood = $false
    }
}

Write-Host ""

# Summary
if ($allGood) {
    Write-Host "🎉 All checks passed! AI-IDE.exe is ready to use." -ForegroundColor Green
    Write-Host ""
    Write-Host "To launch the AI IDE:" -ForegroundColor Yellow
    Write-Host "  PowerShell: .\LAUNCH-WORKING-AI-IDE.ps1" -ForegroundColor Cyan
    Write-Host "  Batch:      LAUNCH-WORKING-AI-IDE.bat" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "The main executable is now named AI-IDE.exe" -ForegroundColor Cyan
} else {
    Write-Host "❌ Some checks failed. Please review the missing components." -ForegroundColor Red
}