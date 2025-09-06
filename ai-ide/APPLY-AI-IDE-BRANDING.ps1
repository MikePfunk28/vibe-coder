# AI IDE Branding Script
# Applies AI IDE branding to VSCode OSS

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AI IDE Branding Application" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$ErrorActionPreference = "Stop"

# Check if we're in the right directory
if (-not (Test-Path "ai-ide-build")) {
    Write-Host "❌ AI IDE build directory not found. Please run the build first." -ForegroundColor Red
    exit 1
}

Write-Host "🎨 Applying AI IDE branding to VSCode OSS..." -ForegroundColor Green

# Step 1: Update product.json
Write-Host "🔄 Updating product.json with AI IDE branding..." -ForegroundColor Yellow

if (Test-Path "ai-ide-product.json") {
    Copy-Item "ai-ide-product.json" -Destination "ai-ide-build/product.json" -Force
    Write-Host "✅ product.json updated" -ForegroundColor Green
} else {
    Write-Host "⚠️  ai-ide-product.json not found, skipping product.json update" -ForegroundColor Yellow
}

# Step 2: Update package.json
Write-Host "🔄 Updating package.json with AI IDE information..." -ForegroundColor Yellow

$packageJsonPath = "ai-ide-build/package.json"
if (Test-Path $packageJsonPath) {
    $packageJson = Get-Content $packageJsonPath | ConvertFrom-Json

    # Update package information
    $packageJson.name = "ai-ide"
    $packageJson.displayName = "AI IDE"
    $packageJson.description = "Advanced AI-Powered Development Environment based on VSCode OSS"
    $packageJson.version = "1.0.0"
    $packageJson.author = "AI IDE Team"
    $packageJson.homepage = "https://github.com/your-username/ai-ide"
    $packageJson.repository = @{
        type = "git"
        url = "https://github.com/your-username/ai-ide.git"
    }
    $packageJson.license = "MIT"

    # Add AI-specific keywords
    $packageJson.keywords = @(
        "ai",
        "ide",
        "development",
        "vscode-oss",
        "code-oss",
        "copilot",
        "cursor",
        "windsurf",
        "electron",
        "typescript",
        "python",
        "playwright",
        "multi-agent"
    )

    # Add AI-specific scripts
    if (-not $packageJson.scripts) {
        $packageJson.scripts = @{}
    }

    $packageJson.scripts."ai-ide:dev" = "yarn watch & node ../backend/main.py"
    $packageJson.scripts."ai-ide:build" = "node ../build-ai-ide.js"
    $packageJson.scripts."ai-ide:package" = "node ../build-exe.js build"
    $packageJson.scripts."ai-ide:start" = "yarn electron"

    # Save updated package.json
    $packageJson | ConvertTo-Json -Depth 10 | Set-Content $packageJsonPath
    Write-Host "✅ package.json updated" -ForegroundColor Green
} else {
    Write-Host "⚠️  package.json not found, skipping update" -ForegroundColor Yellow
}

# Step 3: Create AI-specific directories
Write-Host "📁 Creating AI-specific directories..." -ForegroundColor Yellow

$directories = @(
    "ai-ide-build/resources/ai-assets",
    "ai-ide-build/extensions/ai-assistant",
    "ai-ide-build/extensions/ai-chat",
    "ai-ide-build/extensions/ai-web-search"
)

foreach ($dir in $directories) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "✅ Created directory: $dir" -ForegroundColor Green
    }
}

# Step 4: Copy AI assets
Write-Host "🖼️  Copying AI IDE assets..." -ForegroundColor Yellow

# Create a placeholder logo file
$logoDir = "ai-ide-build/resources/ai-assets"
$logoPath = "$logoDir/ai-ide-logo.png"

if (-not (Test-Path $logoPath)) {
    "AI IDE Logo Placeholder" | Out-File -FilePath $logoPath -Encoding UTF8
    Write-Host "✅ Created placeholder logo" -ForegroundColor Green
}

# Copy branding config
if (Test-Path "ai-ide-product.json") {
    Copy-Item "ai-ide-product.json" -Destination "ai-ide-build/ai-ide-product.json" -Force
    Write-Host "✅ Copied branding configuration" -ForegroundColor Green
}

# Step 5: Update configuration files
Write-Host "⚙️  Updating configuration files..." -ForegroundColor Yellow

# Create .vscode directory if it doesn't exist
$vscodeDir = "ai-ide-build/.vscode"
if (-not (Test-Path $vscodeDir)) {
    New-Item -ItemType Directory -Path $vscodeDir -Force | Out-Null
}

# Update settings.json
$settingsPath = "$vscodeDir/settings.json"
if (-not (Test-Path $settingsPath)) {
    $defaultSettings = @{
        "workbench.colorTheme" = "AI IDE Dark"
        "workbench.iconTheme" = "ai-ide-icons"
        "ai-ide.enableAI" = $true
        "ai-ide.defaultProvider" = "lm-studio"
        "ai-ide.backendUrl" = "http://localhost:8000"
    }

    $defaultSettings | ConvertTo-Json -Depth 10 | Set-Content $settingsPath
    Write-Host "✅ Created default AI IDE settings" -ForegroundColor Green
}

# Update extensions.json
$extensionsPath = "$vscodeDir/extensions.json"
if (-not (Test-Path $extensionsPath)) {
    $recommendedExtensions = @{
        recommendations = @(
            "ai-ide.ai-assistant",
            "ai-ide.ai-chat",
            "ai-ide.ai-web-search"
        )
        unwantedRecommendations = @(
            "github.copilot"
        )
    }

    $recommendedExtensions | ConvertTo-Json -Depth 10 | Set-Content $extensionsPath
    Write-Host "✅ Created AI IDE extension recommendations" -ForegroundColor Green
}

# Step 6: Display branding summary
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  AI IDE Branding Complete!" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "✅ AI IDE branding has been applied successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "📁 Branded IDE location: ai-ide-build/" -ForegroundColor White
Write-Host ""
Write-Host "🎨 Branding changes applied:" -ForegroundColor Yellow
Write-Host "   • Product name: AI IDE" -ForegroundColor White
Write-Host "   • Application ID: ai-ide" -ForegroundColor White
Write-Host "   • Data folder: .ai-ide" -ForegroundColor White
Write-Host "   • Custom branding assets" -ForegroundColor White
Write-Host "   • AI-specific extensions" -ForegroundColor White
Write-Host "   • Default AI settings" -ForegroundColor White
Write-Host ""
Write-Host "🚀 Next steps:" -ForegroundColor Cyan
Write-Host "   • Run LAUNCH-AI-IDE.bat to start the branded IDE" -ForegroundColor White
Write-Host "   • Install AI extensions from the marketplace" -ForegroundColor White
Write-Host "   • Configure AI backend in settings" -ForegroundColor White
Write-Host ""
Write-Host "Happy coding with AI! 🤖" -ForegroundColor Green