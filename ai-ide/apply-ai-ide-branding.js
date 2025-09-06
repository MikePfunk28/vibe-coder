#!/usr/bin/env node

/**
 * AI IDE Branding Script
 * Applies AI IDE branding to VSCode OSS
 */

const fs = require('fs');
const path = require('path');

class AIIDEBranding {
    constructor() {
        this.projectRoot = __dirname;
        this.buildDir = path.join(this.projectRoot, 'ai-ide-build');
        this.brandingConfig = this.loadBrandingConfig();
    }

    loadBrandingConfig() {
        const configPath = path.join(this.projectRoot, 'ai-ide-product.json');
        return JSON.parse(fs.readFileSync(configPath, 'utf8'));
    }

    async applyBranding() {
        console.log('🎨 Applying AI IDE branding to VSCode OSS...');

        if (!fs.existsSync(this.buildDir)) {
            console.error('❌ AI IDE build directory not found. Please run the build first.');
            process.exit(1);
        }

        try {
            // Update product.json
            await this.updateProductJson();

            // Update package.json
            await this.updatePackageJson();

            // Create AI-specific directories
            await this.createAIDirectories();

            // Copy AI assets
            await this.copyAIAssets();

            // Update configuration files
            await this.updateConfigFiles();

            console.log('✅ AI IDE branding applied successfully!');
            console.log(`📁 Branded IDE location: ${this.buildDir}`);

        } catch (error) {
            console.error('❌ Branding failed:', error.message);
            process.exit(1);
        }
    }

    async updateProductJson() {
        const productJsonPath = path.join(this.buildDir, 'product.json');

        if (fs.existsSync(productJsonPath)) {
            console.log('🔄 Updating product.json with AI IDE branding...');

            // Read existing product.json
            const existingProduct = JSON.parse(fs.readFileSync(productJsonPath, 'utf8'));

            // Merge with AI IDE branding
            const brandedProduct = {
                ...existingProduct,
                ...this.brandingConfig
            };

            // Write updated product.json
            fs.writeFileSync(productJsonPath, JSON.stringify(brandedProduct, null, 2));
            console.log('✅ product.json updated');
        } else {
            console.log('📝 Creating new product.json with AI IDE branding...');

            // Create new product.json with AI IDE branding
            fs.writeFileSync(productJsonPath, JSON.stringify(this.brandingConfig, null, 2));
            console.log('✅ product.json created');
        }
    }

    async updatePackageJson() {
        const packageJsonPath = path.join(this.buildDir, 'package.json');

        if (fs.existsSync(packageJsonPath)) {
            console.log('🔄 Updating package.json with AI IDE information...');

            const packageJson = JSON.parse(fs.readFileSync(packageJsonPath, 'utf8'));

            // Update package information
            packageJson.name = 'ai-ide';
            packageJson.displayName = 'AI IDE';
            packageJson.description = 'Advanced AI-Powered Development Environment based on VSCode OSS';
            packageJson.version = '1.0.0';
            packageJson.author = 'AI IDE Team';
            packageJson.homepage = 'https://github.com/your-username/ai-ide';
            packageJson.repository = {
                type: 'git',
                url: 'https://github.com/your-username/ai-ide.git'
            };
            packageJson.license = 'MIT';

            // Add AI-specific keywords
            packageJson.keywords = [
                'ai',
                'ide',
                'development',
                'vscode-oss',
                'code-oss',
                'copilot',
                'cursor',
                'windsurf',
                'electron',
                'typescript',
                'python',
                'playwright',
                'multi-agent'
            ];

            // Add AI-specific scripts
            packageJson.scripts = {
                ...packageJson.scripts,
                'ai-ide:dev': 'yarn watch & node ../backend/main.py',
                'ai-ide:build': 'node ../build-ai-ide.js',
                'ai-ide:package': 'node ../build-exe.js build',
                'ai-ide:start': 'yarn electron'
            };

            // Write updated package.json
            fs.writeFileSync(packageJsonPath, JSON.stringify(packageJson, null, 2));
            console.log('✅ package.json updated');
        }
    }

    async createAIDirectories() {
        console.log('📁 Creating AI-specific directories...');

        const directories = [
            path.join(this.buildDir, 'resources', 'ai-assets'),
            path.join(this.buildDir, 'extensions', 'ai-assistant'),
            path.join(this.buildDir, 'extensions', 'ai-chat'),
            path.join(this.buildDir, 'extensions', 'ai-web-search')
        ];

        for (const dir of directories) {
            if (!fs.existsSync(dir)) {
                fs.mkdirSync(dir, { recursive: true });
                console.log(`✅ Created directory: ${path.relative(this.buildDir, dir)}`);
            }
        }
    }

    async copyAIAssets() {
        console.log('🖼️  Copying AI IDE assets...');

        // Create a simple logo file (in a real implementation, you would copy actual assets)
        const logoDir = path.join(this.buildDir, 'resources', 'ai-assets');
        const logoPath = path.join(logoDir, 'ai-ide-logo.png');

        if (!fs.existsSync(logoPath)) {
            // Create a placeholder file
            fs.writeFileSync(logoPath, 'AI IDE Logo Placeholder');
            console.log('✅ Created placeholder logo');
        }

        // Copy branding config
        const brandingSource = path.join(this.projectRoot, 'ai-ide-product.json');
        const brandingDest = path.join(this.buildDir, 'ai-ide-product.json');

        if (fs.existsSync(brandingSource)) {
            fs.copyFileSync(brandingSource, brandingDest);
            console.log('✅ Copied branding configuration');
        }
    }

    async updateConfigFiles() {
        console.log('⚙️  Updating configuration files...');

        // Update .vscode/settings.json if it exists
        const vscodeDir = path.join(this.buildDir, '.vscode');
        if (!fs.existsSync(vscodeDir)) {
            fs.mkdirSync(vscodeDir, { recursive: true });
        }

        const settingsPath = path.join(vscodeDir, 'settings.json');
        if (!fs.existsSync(settingsPath)) {
            const defaultSettings = {
                "workbench.colorTheme": "AI IDE Dark",
                "workbench.iconTheme": "ai-ide-icons",
                "ai-ide.enableAI": true,
                "ai-ide.defaultProvider": "lm-studio",
                "ai-ide.backendUrl": "http://localhost:8000"
            };

            fs.writeFileSync(settingsPath, JSON.stringify(defaultSettings, null, 2));
            console.log('✅ Created default AI IDE settings');
        }

        // Update .vscode/extensions.json if it exists or create it
        const extensionsPath = path.join(vscodeDir, 'extensions.json');
        if (!fs.existsSync(extensionsPath)) {
            const recommendedExtensions = {
                "recommendations": [
                    "ai-ide.ai-assistant",
                    "ai-ide.ai-chat",
                    "ai-ide.ai-web-search"
                ],
                "unwantedRecommendations": [
                    "github.copilot"
                ]
            };

            fs.writeFileSync(extensionsPath, JSON.stringify(recommendedExtensions, null, 2));
            console.log('✅ Created AI IDE extension recommendations');
        }
    }
}

// Run the branding script
const branding = new AIIDEBranding();
branding.applyBranding().catch(console.error);