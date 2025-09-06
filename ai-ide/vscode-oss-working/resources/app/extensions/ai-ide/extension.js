const vscode = require('vscode');

function activate(context) {
    console.log('🚀 AI IDE Extension activated!');

    // AI Generate Command (Ctrl+K)
    const generateCommand = vscode.commands.registerCommand('ai-ide.generate', async () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            vscode.window.showWarningMessage('No active editor');
            return;
        }

        const selection = editor.selection;
        const selectedText = editor.document.getText(selection);
        
        const prompt = await vscode.window.showInputBox({
            prompt: '🤖 AI Code Generation - What would you like me to create?',
            placeHolder: 'e.g., "create a function that sorts an array", "add error handling", "optimize this code"',
            value: selectedText ? `Modify this code: ${selectedText}` : ''
        });

        if (prompt) {
            // Show progress
            vscode.window.withProgress({
                location: vscode.ProgressLocation.Notification,
                title: "🤖 AI is generating code...",
                cancellable: false
            }, async (progress) => {
                progress.report({ increment: 50 });
                
                // Simulate AI processing
                await new Promise(resolve => setTimeout(resolve, 1000));
                
                const aiResponse = generateAICode(prompt, selectedText, editor.document.languageId);
                
                progress.report({ increment: 100 });
                
                // Insert the generated code
                editor.edit(editBuilder => {
                    if (selection.isEmpty) {
                        editBuilder.insert(selection.start, aiResponse);
                    } else {
                        editBuilder.replace(selection, aiResponse);
                    }
                });
                
                vscode.window.showInformationMessage('✅ AI code generated! Connect to your backend for real AI.');
            });
        }
    });

    // AI Chat Command (Ctrl+L)
    const chatCommand = vscode.commands.registerCommand('ai-ide.chat', () => {
        const panel = vscode.window.createWebviewPanel(
            'ai-ide-chat',
            '🤖 AI Chat',
            vscode.ViewColumn.Beside,
            {
                enableScripts: true,
                retainContextWhenHidden: true
            }
        );

        panel.webview.html = getChatHTML();
        
        // Handle messages from webview
        panel.webview.onDidReceiveMessage(
            message => {
                switch (message.command) {
                    case 'sendMessage':
                        // Here you would connect to your AI backend
                        panel.webview.postMessage({
                            command: 'aiResponse',
                            text: `AI Response: "${message.text}" - Connect me to your backend for real responses!`
                        });
                        break;
                }
            },
            undefined,
            context.subscriptions
        );
    });

    // AI Explain Command
    const explainCommand = vscode.commands.registerCommand('ai-ide.explain', () => {
        const editor = vscode.window.activeTextEditor;
        if (!editor) return;

        const selection = editor.selection;
        const selectedText = editor.document.getText(selection);
        
        if (selectedText) {
            const explanation = explainCode(selectedText, editor.document.languageId);
            vscode.window.showInformationMessage(explanation, { modal: true });
        } else {
            vscode.window.showWarningMessage('Please select some code to explain');
        }
    });

    context.subscriptions.push(generateCommand, chatCommand, explainCommand);

    // Show welcome message
    vscode.window.showInformationMessage(
        '🚀 AI IDE is now active! Use Ctrl+K for code generation, Ctrl+L for chat',
        'Show Features'
    ).then(selection => {
        if (selection === 'Show Features') {
            vscode.commands.executeCommand('ai-ide.chat');
        }
    });
}

function generateAICode(prompt, selectedText, language) {
    // This is a placeholder - connect to your AI backend
    const timestamp = new Date().toISOString();
    
    return `// 🤖 AI Generated Code
// Prompt: ${prompt}
// Language: ${language}
// Generated: ${timestamp}
// Selected: ${selectedText ? 'Yes' : 'No'}

${selectedText ? `// Original code:\n// ${selectedText.split('\n').join('\n// ')}\n\n` : ''}// TODO: Connect this to your AI backend in backend/
// This is a placeholder implementation

function aiGeneratedFunction() {
    // AI would generate real code here based on: ${prompt}
    console.log('🤖 AI IDE: ${prompt}');
    
    ${language === 'javascript' ? `
    // Example JavaScript AI generation
    const result = processUserRequest('${prompt}');
    return result;
    ` : language === 'python' ? `
    # Example Python AI generation
    def process_user_request():
        """${prompt}"""
        return "AI generated result"
    ` : `
    // AI generated code for ${language}
    // Implement: ${prompt}
    `}
}

// 🔗 Next steps:
// 1. Connect to your AI backend at: backend/main.py
// 2. Replace this placeholder with real AI API calls
// 3. Customize the AI responses for your needs
`;
}

function explainCode(code, language) {
    return `🤖 AI Code Explanation:

Language: ${language}
Lines: ${code.split('\n').length}
Characters: ${code.length}

This appears to be ${language} code. Connect me to your AI backend for detailed analysis!

Code snippet:
${code.substring(0, 100)}${code.length > 100 ? '...' : ''}

🔗 To get real AI explanations, connect this extension to your backend/main.py`;
}

function getChatHTML() {
    return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Chat</title>
    <style>
        body {
            font-family: var(--vscode-font-family);
            padding: 20px;
            margin: 0;
            background: var(--vscode-editor-background);
            color: var(--vscode-editor-foreground);
        }
        .header {
            text-align: center;
            margin-bottom: 20px;
            padding: 20px;
            background: var(--vscode-editor-selectionBackground);
            border-radius: 8px;
        }
        .chat-container {
            max-height: 400px;
            overflow-y: auto;
            border: 1px solid var(--vscode-panel-border);
            border-radius: 8px;
            padding: 15px;
            margin-bottom: 15px;
            background: var(--vscode-editor-background);
        }
        .message {
            margin: 10px 0;
            padding: 12px;
            border-radius: 8px;
            max-width: 80%;
        }
        .user-message {
            background: var(--vscode-button-background);
            color: var(--vscode-button-foreground);
            margin-left: auto;
            text-align: right;
        }
        .ai-message {
            background: var(--vscode-editor-selectionBackground);
            margin-right: auto;
        }
        .input-container {
            display: flex;
            gap: 10px;
            align-items: center;
        }
        input {
            flex: 1;
            padding: 12px;
            border: 1px solid var(--vscode-input-border);
            border-radius: 4px;
            background: var(--vscode-input-background);
            color: var(--vscode-input-foreground);
            font-size: 14px;
        }
        button {
            padding: 12px 20px;
            background: var(--vscode-button-background);
            color: var(--vscode-button-foreground);
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 14px;
        }
        button:hover {
            background: var(--vscode-button-hoverBackground);
        }
        .features {
            margin: 20px 0;
            padding: 15px;
            background: var(--vscode-editor-inactiveSelectionBackground);
            border-radius: 8px;
        }
        .feature-list {
            list-style: none;
            padding: 0;
        }
        .feature-list li {
            padding: 5px 0;
            border-bottom: 1px solid var(--vscode-panel-border);
        }
        .feature-list li:last-child {
            border-bottom: none;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🤖 AI IDE Chat Panel</h1>
        <p>Your Cursor-like AI assistant is ready!</p>
    </div>

    <div class="features">
        <h3>✨ Available AI Features:</h3>
        <ul class="feature-list">
            <li>🎯 <strong>Ctrl+K:</strong> AI inline code generation (like Cursor)</li>
            <li>💬 <strong>Ctrl+L:</strong> AI chat panel (this window)</li>
            <li>🔍 <strong>Right-click → AI Explain:</strong> Code explanation</li>
            <li>🚀 <strong>Full VSCode:</strong> All original features included</li>
        </ul>
    </div>

    <div class="chat-container" id="messages">
        <div class="message ai-message">
            <strong>🤖 AI Assistant:</strong> Hello! I'm your AI coding assistant. 
            I'm currently running in demo mode. To unlock full AI capabilities:
            <br><br>
            <strong>1.</strong> Start your AI backend: <code>python backend/main.py</code><br>
            <strong>2.</strong> Connect this extension to your backend<br>
            <strong>3.</strong> Enjoy full AI-powered coding!
            <br><br>
            Try asking me anything about your code!
        </div>
    </div>

    <div class="input-container">
        <input type="text" id="messageInput" placeholder="Ask me anything about your code..." />
        <button onclick="sendMessage()">Send</button>
    </div>

    <script>
        const vscode = acquireVsCodeApi();
        
        function sendMessage() {
            const input = document.getElementById('messageInput');
            const messages = document.getElementById('messages');
            
            if (input.value.trim()) {
                // Add user message
                const userMsg = document.createElement('div');
                userMsg.className = 'message user-message';
                userMsg.innerHTML = '<strong>You:</strong> ' + input.value;
                messages.appendChild(userMsg);
                
                // Send to extension
                vscode.postMessage({
                    command: 'sendMessage',
                    text: input.value
                });
                
                input.value = '';
                messages.scrollTop = messages.scrollHeight;
            }
        }
        
        // Listen for messages from extension
        window.addEventListener('message', event => {
            const message = event.data;
            if (message.command === 'aiResponse') {
                const messages = document.getElementById('messages');
                const aiMsg = document.createElement('div');
                aiMsg.className = 'message ai-message';
                aiMsg.innerHTML = '<strong>🤖 AI:</strong> ' + message.text;
                messages.appendChild(aiMsg);
                messages.scrollTop = messages.scrollHeight;
            }
        });
        
        document.getElementById('messageInput').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                sendMessage();
            }
        });
    </script>
</body>
</html>`;
}

function deactivate() {}

module.exports = {
    activate,
    deactivate
};
