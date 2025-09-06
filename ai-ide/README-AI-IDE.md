# 🤖 AI IDE - VS Code OSS with AI Enhancements

## 🌟 Overview

AI IDE is a powerful development environment built on a complete VS Code OSS (Open Source Software) fork, enhanced with cutting-edge AI capabilities. This is not just an extension for VS Code, but a full IDE with AI as a first-class citizen.

## 🚀 Features

### ✨ AI-Powered Development
- **Integrated AI Assistant** - Built directly into the IDE
- **Multi-Model Support** - Works with various AI providers (OpenRouter.ai, Ollama, LM Studio, etc.)
- **Code Generation** - Generate code from natural language descriptions
- **Code Completion** - Intelligent autocomplete with AI assistance
- **Code Review** - Automated code analysis and suggestions
- **Debugging Help** - AI-powered debugging assistance
- **Documentation** - Automatic documentation generation

### 🧠 Advanced AI Capabilities
- **Multi-Agent System** - Different AI agents for different tasks
- **Web Search Integration** - Real-time information access
- **Semantic Search** - Intelligent codebase search
- **Context Awareness** - Understands your project context
- **Workflow Automation** - Automated development workflows

### 🛠️ VS Code OSS Foundation
- **Complete VS Code Compatibility** - All VS Code features and extensions
- **Custom Branding** - Distinct identity from standard VS Code
- **Extension Ecosystem** - Access to the Open VSX marketplace
- **Cross-Platform** - Works on Windows, macOS, and Linux

## 📦 Installation

### Prerequisites
- Node.js 18.0.0 or later
- Yarn package manager
- Python 3.11 or later (for backend services)
- Git for version control

### Quick Setup
1. Run the setup script:
   ```powershell
   .\SETUP-AI-IDE.ps1
   ```

2. Launch the AI IDE:
   ```powershell
   .\LAUNCH-AI-IDE.ps1
   ```
   or
   ```batch
   LAUNCH-AI-IDE.bat
   ```

## 🎮 Usage

### Starting the IDE
- Run `LAUNCH-AI-IDE.ps1` (PowerShell) or `LAUNCH-AI-IDE.bat` (Windows Command Prompt)

### AI Features
- **Ctrl+K** - AI Code Generation
- **Ctrl+L** - AI Chat
- **Ctrl+Shift+E** - Explain Code
- **Status Bar** - Check AI status and configuration

### Backend Services
To use all AI features, you'll need to start the backend services:
```powershell
cd backend
python main.py
```

## ⚙️ Configuration

### Environment Variables
```bash
# Optional: OpenRouter.ai API key for cloud models
OPENROUTER_API_KEY=your_key_here

# Optional: Other AI service API keys
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

### AI Provider Setup
1. **Local Models (Recommended for Privacy)**
   - Install Ollama: https://ollama.ai
   - Install LM Studio: https://lmstudio.ai

2. **Cloud Models**
   - Sign up for OpenRouter.ai
   - Set your API key in the environment variables

## 🎯 Key Differences from Standard VS Code

| Feature | Standard VS Code | AI IDE |
|---------|------------------|--------|
| AI Integration | Extensions only | Built-in, native integration |
| Identity | Microsoft VS Code | Distinct AI IDE branding |
| Data Folder | .vscode | .ai-ide |
| Extensions | VS Marketplace | Open VSX + AI-specific extensions |
| AI Features | Limited | Comprehensive multi-model AI |

## 🤝 Contributing

We welcome contributions to the AI IDE project! Please see our contributing guidelines for more information.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Microsoft for VS Code OSS
- The open-source community for various extensions and tools
- AI service providers for making advanced AI accessible