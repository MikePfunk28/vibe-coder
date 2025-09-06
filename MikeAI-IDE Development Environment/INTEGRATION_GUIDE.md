# MikeAI-IDE Integration Guide

This document provides a complete guide for integrating the MikeAI-IDE components with VS Code OSS to create a fully functional AI-powered development environment.

## Architecture Overview

The MikeAI-IDE system consists of several layers:

1. **React Components** - UI components for AI features
2. **Service Layer** - TypeScript services for AI operations
3. **Backend API** - Supabase Edge Functions with Hono server
4. **Database** - Supabase KV store for data persistence
5. **VS Code Integration** - Extensions and core modifications

## Quick Start

### 1. Current Functional Components

The following components are ready for integration:

- `IDEInterface` - Complete VS Code-like interface with AI features
- `MemoryViewer` - Memory management and context visualization
- `AgentDashboard` - AI agent control and communication
- `AIService` - Complete API service layer

### 2. Backend Setup

The backend is already configured and running:

- **Base URL**: `https://${projectId}.supabase.co/functions/v1/make-server-0c4ad0e5`
- **Database**: Supabase KV store with all necessary schemas
- **API Endpoints**: Full CRUD operations for models, agents, memory, and chat

### 3. VS Code Extension Integration

#### Phase 1: Extension Development

Create a VS Code extension that embeds the React components:

```typescript
// src/extension.ts
import * as vscode from 'vscode';
import { IDEInterfaceProvider } from './webviews/IDEInterfaceProvider';
import { MemoryViewerProvider } from './webviews/MemoryViewerProvider';
import { AgentDashboardProvider } from './webviews/AgentDashboardProvider';

export function activate(context: vscode.ExtensionContext) {
    // Register webview providers
    const ideProvider = new IDEInterfaceProvider(context.extensionUri);
    const memoryProvider = new MemoryViewerProvider(context.extensionUri);
    const agentProvider = new AgentDashboardProvider(context.extensionUri);

    // Register commands
    context.subscriptions.push(
        vscode.commands.registerCommand('mikeai.showIDE', () => {
            ideProvider.createOrShow();
        }),
        vscode.commands.registerCommand('mikeai.showMemory', () => {
            memoryProvider.createOrShow();
        }),
        vscode.commands.registerCommand('mikeai.showAgents', () => {
            agentProvider.createOrShow();
        })
    );

    // Add to activity bar
    const treeDataProvider = new MikeAITreeDataProvider();
    vscode.window.createTreeView('mikeai-explorer', {
        treeDataProvider
    });
}
```

#### Phase 2: Webview Providers

Create webview providers for each component:

```typescript
// src/webviews/IDEInterfaceProvider.ts
import * as vscode from 'vscode';

export class IDEInterfaceProvider {
    public static readonly viewType = 'mikeai.ideInterface';
    private _panel: vscode.WebviewPanel | undefined;

    constructor(private readonly _extensionUri: vscode.Uri) {}

    public createOrShow() {
        if (this._panel) {
            this._panel.reveal();
            return;
        }

        this._panel = vscode.window.createWebviewPanel(
            IDEInterfaceProvider.viewType,
            'MikeAI IDE',
            vscode.ViewColumn.One,
            {
                enableScripts: true,
                localResourceRoots: [this._extensionUri]
            }
        );

        this._panel.webview.html = this._getHtmlForWebview();
        
        // Handle messages from webview
        this._panel.webview.onDidReceiveMessage(
            message => {
                switch (message.command) {
                    case 'fileChanged':
                        // Update VS Code editor
                        break;
                    case 'modelStatusChanged':
                        // Update status bar
                        break;
                }
            }
        );
    }

    private _getHtmlForWebview(): string {
        // Bundle the React component and return HTML
        return `<!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>MikeAI IDE</title>
        </head>
        <body>
            <div id="root"></div>
            <script src="bundled-ide-interface.js"></script>
        </body>
        </html>`;
    }
}
```

#### Phase 3: Package.json Configuration

```json
{
    "name": "mikeai-ide",
    "displayName": "MikeAI IDE",
    "description": "AI-powered development environment",
    "version": "1.0.0",
    "engines": {
        "vscode": "^1.74.0"
    },
    "categories": ["Other"],
    "activationEvents": ["*"],
    "main": "./out/extension.js",
    "contributes": {
        "commands": [
            {
                "command": "mikeai.showIDE",
                "title": "Open MikeAI IDE",
                "category": "MikeAI"
            },
            {
                "command": "mikeai.showMemory",
                "title": "Show Memory Viewer",
                "category": "MikeAI"
            },
            {
                "command": "mikeai.showAgents",
                "title": "Show Agent Dashboard",
                "category": "MikeAI"
            }
        ],
        "views": {
            "explorer": [
                {
                    "id": "mikeai-explorer",
                    "name": "MikeAI",
                    "when": "true"
                }
            ]
        },
        "viewsContainers": {
            "activitybar": [
                {
                    "id": "mikeai",
                    "title": "MikeAI",
                    "icon": "$(robot)"
                }
            ]
        }
    }
}
```

## VS Code Fork Integration

### Core Modifications

For deeper integration, modify VS Code OSS directly:

#### 1. Workbench Layout Changes

```typescript
// src/vs/workbench/browser/layout.ts
// Add MikeAI panels to workbench layout

export class WorkbenchLayout {
    private _mikeAIPanels: MikeAIPanelService;
    
    constructor() {
        // Initialize MikeAI panels
        this._mikeAIPanels = new MikeAIPanelService();
    }
}
```

#### 2. Activity Bar Integration

```typescript
// src/vs/workbench/browser/parts/activitybar/activitybarPart.ts
// Add MikeAI activity bar item

const MIKEAI_ACTIVITY: IActivity = {
    id: 'workbench.view.mikeai',
    name: 'MikeAI',
    keybindingId: 'workbench.view