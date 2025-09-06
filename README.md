<h1 align="center">AI IDE - VS Code OSS Fork with Advanced AI</h1>

<p align="center">
  A powerful AI-powered development environment built on a complete VS Code OSS fork, enhanced with cutting-edge AI technologies
</p>

<p align="center">
  <a href="https://youtu.be/HH7TZFgoqEQ" target="_blank">
    <img
      src="./assets/banner.png" width="600"
    />
  </a>
</p>

## 🌟 Overview

This project is a complete fork of VS Code OSS (Open Source Software) that has been enhanced with advanced AI capabilities. Unlike simple AI extensions for existing IDEs, this is a full IDE built from the ground up with AI as a first-class citizen - similar to Cursor and Windsurf but with more comprehensive AI integration.

## 🚀 Quick Start

To get started quickly with the AI IDE, you can now use our working solution:

### Option 1: Use Pre-built VS Code OSS (Recommended)
```bash
# Navigate to the AI IDE directory
cd ai-ide

# Launch the working AI IDE
./LAUNCH-WORKING-AI-IDE.ps1
# Or on Windows: LAUNCH-WORKING-AI-IDE.bat
```

### Option 2: Build from Source (Advanced)
If you want to build from source, follow the complete build instructions in [BUILD-README.md](BUILD-README.md).

## 📋 Prerequisites

- Node.js 18.0.0 or later
- Python 3.11 or later
- Git for version control

## 🎯 Key Features

- **VS Code Foundation**: Built on the complete VS Code OSS codebase for full compatibility
- **Multi-Agent AI System**: Specialized agents for coding, research, reasoning, and testing
- **Advanced AI Integration**: Deep AI integration throughout the IDE, not just as an extension
- **Local AI Support**: Works with local models via LM Studio for privacy and performance
- **Web-Enabled Research**: AI can search the web and access documentation in real-time
- **Self-Improving AI**: Darwin-Gödel model that learns and improves over time

## 📁 Project Structure

```
.
├── ai-ide/
│   ├── code-oss/                 # VSCode OSS source code
│   ├── ai-ide-build/             # Built AI IDE with VS Code OSS foundation
│   ├── extensions/               # AI-specific extensions
│   │   ├── ai-assistant/         # Main AI assistant extension
│   │   ├── ai-chat/              # AI chat extension
│   │   └── ai-web-search/        # Web search extension
│   ├── backend/                  # AI backend services
│   ├── LAUNCH-AI-IDE.ps1         # PowerShell launch script
│   ├── LAUNCH-AI-IDE.bat         # Batch launch script
│   └── README-AI-IDE.md          # AI IDE documentation
├── README.md                     # Main project documentation
├── GETTING-STARTED.md            # Getting started guide
└── SETUP-AI-IDE.ps1              # Complete setup script
```

## 🛠️ Installation

### Quick Setup (Working Solution)
```bash
# Navigate to the AI IDE directory
cd ai-ide

# Launch the working AI IDE
./LAUNCH-WORKING-AI-IDE.ps1

# The IDE will start with the pre-built VS Code OSS
```

### Manual Build (Advanced Users)
For those who want to build from source:

```bash
# Navigate to the VS Code OSS based IDE
cd ai-ide/code-oss

# Install dependencies (using yarn to avoid peer dependency issues)
yarn install --ignore-engines

# Compile the core application
npx gulp compile-build
```

### Development Mode
```bash
# Run AI IDE in development mode
npm run dev

# Run backend separately
npm run dev:backend
```

## 📦 Building & Packaging

```bash
# Create a standalone executable for the current platform
npm run build:exe

# Or build executables for all supported platforms
npm run build:exe:all

# Package for distribution
npm run package

# Complete distribution build
npm run dist
```

## 🎯 How It Works

The AI IDE works by:

1. **Foundation**: Using VS Code OSS as the complete base (not just an extension)
2. **AI Enhancement**: Adding comprehensive AI capabilities throughout the IDE
3. **Multi-Agent System**: Employing specialized AI agents for different tasks
4. **Local & Cloud Models**: Supporting both local models (via LM Studio) and cloud APIs
5. **Advanced Reasoning**: Using Chain-of-Thought and ReAct frameworks for complex problem solving

## 🏗️ Architecture

```mermaid
graph TD
    A[AI IDE - VS Code OSS Fork] --> B[VS Code OSS Foundation]
    A --> C[AI Enhancement Layer]
    A --> D[AI Backend System]

    B --> B1[Complete VS Code Editor]
    B --> B2[Extension System]
    B --> B3[Terminal Integration]
    B --> B4[File Management]

    C --> C1[Built-in AI Extensions]
    C --> C2[Multi-Agent Chat System]
    C --> C3[Advanced Search Dashboard]
    C --> C4[Semantic Code Analysis]

    D --> D1[Multi-Agent AI System]
    D --> D2[Playwright Web Automation]
    D --> D3[RAG Pipeline]
    D --> D4[Semantic Search Engine]
```

## 🆚 Competitive Advantages

### vs **VSCode + GitHub Copilot**
- ✅ **Multi-Agent System** vs Single AI assistant
- ✅ **Self-Improving AI** vs Static model
- ✅ **Advanced Reasoning** vs Simple completion
- ✅ **Web-Enabled Research** vs Limited context
- ✅ **Local Model Support** vs Cloud dependency

### vs **Cursor**
- ✅ **More Comprehensive AI Integration**
- ✅ **Web Search and RAG Capabilities**
- ✅ **Specialized Agent Architecture**
- ✅ **Real-time Documentation Access**
- ✅ **Advanced Context Management**

## 📚 Documentation

- [Getting Started Guide](GETTING-STARTED.md) - Complete instructions to get the AI IDE working
- [AI IDE Documentation](ai-ide/README-AI-IDE.md) - Detailed AI IDE documentation
- [Setup Guide](ai-ide/SETUP-GUIDE.md) - Detailed installation and configuration
- [Development Flow](flow.py) - Core AI agent implementation
- [Design Document](docs/design.md) - Technical architecture and implementation details

## 🧪 Examples

We provide an example `project` of SaaS product homepage for testing the IDE.

To run the page:
```
cd project
npm install
npm run dev
```

## 📈 Project Status

This project is actively being developed with regular updates. Check [PROJECT-STATUS.md](PROJECT-STATUS.md) for the latest progress and roadmap.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ✅ Working Solution

We now have a working solution that uses a pre-built VS Code OSS as the foundation:

1. **Pre-built VS Code OSS**: Located in `ai-ide/vscode-oss-working/`
2. **Easy Launch Scripts**:
   - PowerShell: `ai-ide/LAUNCH-WORKING-AI-IDE.ps1`
   - Batch: `ai-ide/LAUNCH-WORKING-AI-IDE.bat`
3. **AI Extensions**: Can be installed through the VS Code marketplace
4. **AI Backend**: Configure in settings to connect to your preferred AI models

This approach provides a stable, working AI IDE without the complexity of building VS Code from source.
