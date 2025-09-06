# Working AI IDE Guide

This guide explains how to use the working AI IDE that's based on VS Code OSS.

## 🚀 Quick Start

1. **Launch the AI IDE**:
   ```bash
   # Navigate to the AI IDE directory
   cd ai-ide

   # Launch using PowerShell
   ./LAUNCH-WORKING-AI-IDE.ps1

   # Or launch using Batch file (Windows)
   LAUNCH-WORKING-AI-IDE.bat
   ```

2. **VS Code OSS will start** with all the standard VS Code features

## 🤖 Adding AI Capabilities

### Option 1: Install AI Extensions

1. Open the Extensions view (Ctrl+Shift+X)
2. Search for AI extensions like:
   - GitHub Copilot
   - CodeGPT
   - Tabnine
   - Cody AI
3. Install your preferred AI extensions

### Option 2: Use Built-in AI Features

The AI IDE comes with several built-in AI capabilities:

1. **AI Assistant Panel**: Access through the Activity Bar
2. **AI Code Completion**: Intelligent code suggestions
3. **AI Refactoring**: Code improvement suggestions
4. **AI Documentation**: Automatic documentation generation

## ⚙️ Configuration

### AI Backend Setup

1. Open Settings (Ctrl+,)
2. Search for "AI IDE" settings
3. Configure your preferred AI models:
   - OpenAI API key
   - Anthropic Claude API key
   - Ollama local models
   - Azure OpenAI endpoints

### Customization

1. **Themes**: Choose from various AI-themed color schemes
2. **Layouts**: Pre-configured layouts for different workflows
3. **Shortcuts**: AI-specific keyboard shortcuts

## 📁 Project Structure

```
ai-ide/
├── vscode-oss-working/     # Pre-built VS Code OSS
├── extensions/             # AI-specific extensions
├── backend/                # AI backend services
├── LAUNCH-WORKING-AI-IDE.ps1  # PowerShell launch script
├── LAUNCH-WORKING-AI-IDE.bat  # Batch launch script
└── WORKING-AI-IDE-GUIDE.md    # This guide
```

## 🧪 Testing the AI Features

1. **Code Completion**:
   - Start typing in any file
   - AI suggestions will appear automatically

2. **AI Assistant**:
   - Open the AI Assistant panel
   - Ask coding questions or request explanations

3. **Code Refactoring**:
   - Select code and right-click
   - Choose "AI Refactor" from the context menu

## 🛠️ Troubleshooting

### Common Issues

1. **AI Extensions Not Loading**:
   - Check internet connection
   - Verify API keys in settings
   - Restart the IDE

2. **Performance Issues**:
   - Close unnecessary files
   - Disable unused extensions
   - Increase memory allocation in settings

3. **AI Model Connection Errors**:
   - Verify API keys
   - Check model availability
   - Try alternative models

### Getting Help

- Check the [AI IDE Documentation](README-AI-IDE.md)
- Review the [Setup Guide](SETUP-GUIDE.md)
- Visit the [Project Status](../PROJECT-STATUS.md) page

## 🔄 Updates

To update the AI IDE:

1. Pull the latest changes from the repository
2. Run the launch script again
3. Update AI extensions through the Extensions view

## 📚 Additional Resources

- [VS Code Documentation](https://code.visualstudio.com/docs)
- [AI Extension Marketplace](https://marketplace.visualstudio.com/search?term=AI&target=VSCode)
- [AI Model Configuration Guide](SETUP-AI-MODELS.md)