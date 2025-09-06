# AI IDE Branding Script for Working Build
# Applies AI IDE branding to the pre-built VS Code OSS

Write-Host "========================================" -ForegroundColor Green
Write-Host "   AI IDE Branding Application" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""

# Navigate to the script directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

Write-Host "Applying AI IDE branding to working VS Code OSS build..." -ForegroundColor Yellow
Write-Host ""

# Check if the working directory exists
if (-not (Test-Path "vscode-oss-working")) {
    Write-Host "❌ Error: vscode-oss-working directory not found!" -ForegroundColor Red
    Write-Host "Please ensure you have the working VS Code OSS build." -ForegroundColor Red
    exit 1
}

# Check if the app directory exists
$appDir = "vscode-oss-working\resources\app"
if (-not (Test-Path $appDir)) {
    Write-Host "❌ Error: $appDir directory not found!" -ForegroundColor Red
    exit 1
}

# Check if product.json exists
$productJsonPath = "$appDir\product.json"
if (-not (Test-Path $productJsonPath)) {
    Write-Host "❌ Error: product.json not found at $productJsonPath!" -ForegroundColor Red
    exit 1
}

Write-Host "✅ Found product.json at $productJsonPath" -ForegroundColor Green
Write-Host "Updating branding information..." -ForegroundColor Yellow

# Read the current product.json
$productJson = Get-Content $productJsonPath -Raw | ConvertFrom-Json

# Update branding information
$productJson.nameShort = "AI IDE"
$productJson.nameLong = "AI IDE - Advanced AI-Powered Development Environment"
$productJson.applicationName = "ai-ide"
$productJson.dataFolderName = ".ai-ide"
$productJson.serverDataFolderName = ".ai-ide-server"
$productJson.win32MutexName = "aiide"
$productJson.win32DirName = "AI IDE"
$productJson.win32NameVersion = "AI IDE"
$productJson.win32RegValueName = "AIIDE"
$productJson.win32AppUserModelId = "dev.ai-ide.app"
$productJson.darwinBundleIdentifier = "dev.ai-ide.app"
$productJson.linuxIconName = "ai-ide"
$productJson.urlProtocol = "ai-ide"
$productJson.serverApplicationName = "ai-ide-server"
$productJson.tunnelApplicationName = "ai-ide-tunnel"
$productJson.win32TunnelServiceMutex = "aiide-tunnelservice"
$productJson.win32TunnelMutex = "aiide-tunnel"
$productJson.win32ShellNameShort = "AI &IDE"

# Update URLs to point to AI IDE resources
$productJson.licenseUrl = "https://github.com/your-username/ai-ide/blob/main/LICENSE"
$productJson.serverLicenseUrl = "https://github.com/your-username/ai-ide/blob/main/LICENSE"
$productJson.reportIssueUrl = "https://github.com/your-username/ai-ide/issues/new"
$productJson.downloadUrl = "https://github.com/your-username/ai-ide"
$productJson.updateUrl = "https://github.com/your-username/ai-ide/releases"
$productJson.webUrl = "https://ai-ide.dev"
$productJson.webEndpointUrl = "https://ai-ide-cdn.net"
$productJson.webEndpointUrlTemplate = "https://{{uuid}}.ai-ide-cdn.net/{{quality}}/{{commit}}"
$productJson.nlsCoreBaseUrl = "https://ai-ide-cdn.net/nls/"
$productJson.webviewContentExternalBaseUrlTemplate = "https://{{uuid}}.ai-ide-cdn.net/{{quality}}/{{commit}}/out/vs/workbench/contrib/webview/browser/pre/"

# Update extensions gallery to use Open VSX (more appropriate for a fork)
$productJson.extensionsGallery.serviceUrl = "https://open-vsx.org/vscode/gallery"
$productJson.extensionsGallery.itemUrl = "https://open-vsx.org/vscode/items"
$productJson.extensionsGallery.publisherUrl = "https://open-vsx.org/vscode/publishers"
$productJson.extensionsGallery.resourceUrlTemplate = "https://{publisher}.open-vsx.org/{publisher}/{name}/{version}/{path}"
$productJson.extensionsGallery.extensionUrlTemplate = "https://open-vsx.org/vscode/gallery/{publisher}/{name}/latest"
$productJson.extensionsGallery.controlUrl = "https://ai-ide-cdn.net/extensions/marketplace.json"
$productJson.extensionsGallery.mcpUrl = "https://ai-ide-cdn.net/mcp/servers.json"

# Update server greeting and license information
$productJson.serverGreeting = @(
    "Welcome to AI IDE Server!",
    "",
    "AI IDE is an advanced AI-powered development environment built on VSCode OSS.",
    "Documentation: https://docs.ai-ide.dev",
    "License: https://github.com/your-username/ai-ide/blob/main/LICENSE"
)

$productJson.serverLicense = @(
    "AI IDE is licensed under the MIT License.",
    "",
    "Copyright (c) 2025 AI IDE Team",
    "",
    "Permission is hereby granted, free of charge, to any person obtaining a copy",
    "of this software and associated documentation files (the 'Software'), to deal",
    "in the Software without restriction, including without limitation the rights",
    "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell",
    "copies of the Software, and to permit persons to whom the Software is",
    "furnished to do so, subject to the following conditions:",
    "",
    "The above copyright notice and this permission notice shall be included in all",
    "copies or substantial portions of the Software."
)

$productJson.serverLicensePrompt = "AI IDE is licensed under the MIT License. Do you agree to the terms?"

# Save the updated product.json
$productJson | ConvertTo-Json -Depth 100 | Set-Content $productJsonPath

Write-Host "✅ Branding information updated successfully!" -ForegroundColor Green
Write-Host ""

# Create/update the AI IDE specific configuration
$configDir = "vscode-oss-working\.ai-ide"
if (-not (Test-Path $configDir)) {
    New-Item -ItemType Directory -Path $configDir | Out-Null
    Write-Host "✅ Created AI IDE configuration directory" -ForegroundColor Green
}

# Create AI IDE settings file
$aiIdeSettings = @{
    "ai-ide.enableAI" = $true
    "ai-ide.enableWebSearch" = $true
    "ai-ide.enablePlaywright" = $true
    "ai-ide.enableMultiAgent" = $true
    "ai-ide.enableSemanticSearch" = $true
    "ai-ide.enableRAG" = $true
    "ai-ide.defaultAIProvider" = "lm-studio"
    "ai-ide.backendPort" = 8000
    "ai-ide.website" = "https://ai-ide.dev"
    "ai-ide.documentation" = "https://docs.ai-ide.dev"
    "ai-ide.repository" = "https://github.com/your-username/ai-ide"
}

$aiIdeSettingsPath = "$configDir\settings.json"
$aiIdeSettings | ConvertTo-Json | Set-Content $aiIdeSettingsPath
Write-Host "✅ Created AI IDE specific settings" -ForegroundColor Green

Write-Host ""
Write-Host "🎉 AI IDE branding applied successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "The VS Code OSS build is now branded as AI IDE." -ForegroundColor Cyan
Write-Host "You can launch it using the LAUNCH-WORKING-AI-IDE scripts." -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "1. Launch the AI IDE: .\LAUNCH-WORKING-AI-IDE.ps1" -ForegroundColor Cyan
Write-Host "2. Install AI extensions from the marketplace" -ForegroundColor Cyan
Write-Host "3. Configure your AI models in the settings" -ForegroundColor Cyan