import React, { useState, useEffect } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './ui/tabs';
import { Badge } from './ui/badge';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { Textarea } from './ui/textarea';
import { ScrollArea } from './ui/scroll-area';
import { Separator } from './ui/separator';
import { 
  Brain, 
  Bot, 
  Code, 
  Database, 
  FileCode, 
  Terminal, 
  Search, 
  Settings,
  Play,
  Pause,
  CircleDot,
  MessageSquare,
  Send,
  FolderOpen,
  File,
  GitBranch
} from 'lucide-react';
import { aiService, AIModel, Agent, MemoryContext } from '../services/aiService';

interface FileItem {
  name: string;
  type: 'file' | 'folder';
  path: string;
  children?: FileItem[];
}

export const IDEInterface: React.FC = () => {
  const [models, setModels] = useState<AIModel[]>([]);
  const [agents, setAgents] = useState<Agent[]>([]);
  const [currentFile, setCurrentFile] = useState<string>('App.tsx');
  const [fileContent, setFileContent] = useState<string>(`import React from 'react';

export default function App() {
  return (
    <div className="p-4">
      <h1>Welcome to MikeAI-IDE</h1>
      <p>Your AI-powered development environment</p>
    </div>
  );
}`);
  const [chatMessages, setChatMessages] = useState<Array<{ id: string; text: string; sender: 'user' | 'ai'; timestamp: string }>>([]);
  const [chatInput, setChatInput] = useState('');
  const [memoryContexts, setMemoryContexts] = useState<MemoryContext[]>([]);
  const [activePanel, setActivePanel] = useState<'explorer' | 'ai' | 'memory' | 'agents'>('explorer');

  const fileStructure: FileItem[] = [
    {
      name: 'src',
      type: 'folder',
      path: '/src',
      children: [
        { name: 'App.tsx', type: 'file', path: '/src/App.tsx' },
        { name: 'index.ts', type: 'file', path: '/src/index.ts' },
        { name: 'components', type: 'folder', path: '/src/components', children: [
          { name: 'Button.tsx', type: 'file', path: '/src/components/Button.tsx' },
          { name: 'Input.tsx', type: 'file', path: '/src/components/Input.tsx' }
        ]}
      ]
    },
    { name: 'package.json', type: 'file', path: '/package.json' },
    { name: 'README.md', type: 'file', path: '/README.md' }
  ];

  useEffect(() => {
    loadData();
    aiService.initializeDefaults();
  }, []);

  const loadData = async () => {
    try {
      const [modelsData, agentsData, contextsData] = await Promise.all([
        aiService.getModels(),
        aiService.getAgents(),
        aiService.getAllContexts()
      ]);
      setModels(modelsData);
      setAgents(agentsData);
      setMemoryContexts(contextsData);
    } catch (error) {
      console.error('Failed to load data:', error);
    }
  };

  const handleModelStatusChange = async (modelId: string, status: AIModel['status']) => {
    try {
      const updatedModels = await aiService.updateModelStatus(modelId, status);
      setModels(updatedModels);
    } catch (error) {
      console.error('Failed to update model status:', error);
    }
  };

  const handleAgentStatusChange = async (agentId: string, status: Agent['status']) => {
    try {
      const updatedAgents = await aiService.updateAgentStatus(agentId, status);
      setAgents(updatedAgents);
    } catch (error) {
      console.error('Failed to update agent status:', error);
    }
  };

  const handleSendMessage = async () => {
    if (!chatInput.trim()) return;

    const userMessage = {
      id: Date.now().toString(),
      text: chatInput,
      sender: 'user' as const,
      timestamp: new Date().toISOString()
    };

    setChatMessages(prev => [...prev, userMessage]);
    setChatInput('');

    try {
      const response = await aiService.sendChatMessage(chatInput, agents[0]?.id, { currentFile });
      const aiMessage = {
        id: (Date.now() + 1).toString(),
        text: response.response,
        sender: 'ai' as const,
        timestamp: new Date().toISOString()
      };
      setChatMessages(prev => [...prev, aiMessage]);
    } catch (error) {
      console.error('Failed to send message:', error);
    }
  };

  const handleFileSelect = (filePath: string) => {
    setCurrentFile(filePath);
    // Simulate loading file content
    setFileContent(`// Content of ${filePath}
// This would be loaded from your file system in a real implementation

export default function Component() {
  return <div>Hello from ${filePath}</div>;
}`);
  };

  const renderFileTree = (items: FileItem[], level = 0) => {
    return items.map((item) => (
      <div key={item.path} style={{ marginLeft: level * 16 }}>
        <div 
          className="flex items-center gap-2 py-1 px-2 hover:bg-accent rounded cursor-pointer"
          onClick={() => item.type === 'file' && handleFileSelect(item.path)}
        >
          {item.type === 'folder' ? <FolderOpen className="h-4 w-4" /> : <File className="h-4 w-4" />}
          <span className="text-sm">{item.name}</span>
        </div>
        {item.children && renderFileTree(item.children, level + 1)}
      </div>
    ));
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'active': return 'bg-green-500';
      case 'working': return 'bg-blue-500';
      case 'loading': return 'bg-yellow-500';
      case 'error': return 'bg-red-500';
      default: return 'bg-gray-400';
    }
  };

  return (
    <div className="h-screen flex flex-col bg-background">
      {/* Title Bar */}
      <div className="h-8 bg-primary/10 flex items-center justify-between px-4 border-b">
        <div className="flex items-center gap-2">
          <Brain className="h-4 w-4" />
          <span className="text-sm font-medium">MikeAI-IDE - Enhanced VS Code</span>
        </div>
        <div className="flex gap-1">
          <div className="w-3 h-3 bg-yellow-400 rounded-full"></div>
          <div className="w-3 h-3 bg-green-400 rounded-full"></div>
          <div className="w-3 h-3 bg-red-400 rounded-full"></div>
        </div>
      </div>

      {/* Menu Bar */}
      <div className="h-6 bg-secondary/20 flex items-center px-4 border-b">
        <div className="flex gap-4 text-sm">
          <span className="hover:bg-accent px-2 py-1 rounded cursor-pointer">File</span>
          <span className="hover:bg-accent px-2 py-1 rounded cursor-pointer">Edit</span>
          <span className="hover:bg-accent px-2 py-1 rounded cursor-pointer">View</span>
          <span className="hover:bg-accent px-2 py-1 rounded cursor-pointer">AI Models</span>
          <span className="hover:bg-accent px-2 py-1 rounded cursor-pointer">Agents</span>
          <span className="hover:bg-accent px-2 py-1 rounded cursor-pointer">Memory</span>
          <span className="hover:bg-accent px-2 py-1 rounded cursor-pointer">Help</span>
        </div>
      </div>

      <div className="flex flex-1 overflow-hidden">
        {/* Activity Bar */}
        <div className="w-12 bg-accent/20 flex flex-col items-center py-2 gap-2 border-r">
          <Button
            variant={activePanel === 'explorer' ? 'default' : 'ghost'}
            size="icon"
            onClick={() => setActivePanel('explorer')}
          >
            <FolderOpen className="h-4 w-4" />
          </Button>
          <Button
            variant={activePanel === 'ai' ? 'default' : 'ghost'}
            size="icon"
            onClick={() => setActivePanel('ai')}
          >
            <Bot className="h-4 w-4" />
          </Button>
          <Button
            variant={activePanel === 'memory' ? 'default' : 'ghost'}
            size="icon"
            onClick={() => setActivePanel('memory')}
          >
            <Database className="h-4 w-4" />
          </Button>
          <Button
            variant={activePanel === 'agents' ? 'default' : 'ghost'}
            size="icon"
            onClick={() => setActivePanel('agents')}
          >
            <Brain className="h-4 w-4" />
          </Button>
        </div>

        {/* Sidebar */}
        <div className="w-64 bg-secondary/10 border-r">
          <ScrollArea className="h-full">
            {activePanel === 'explorer' && (
              <div className="p-4">
                <h3 className="font-medium mb-3">Explorer</h3>
                {renderFileTree(fileStructure)}
              </div>
            )}

            {activePanel === 'ai' && (
              <div className="p-4 space-y-4">
                <h3 className="font-medium">AI Models</h3>
                {models.map((model) => (
                  <Card key={model.id} className="p-3">
                    <div className="flex items-center justify-between mb-2">
                      <div className="flex items-center gap-2">
                        <div className={`w-2 h-2 rounded-full ${getStatusColor(model.status)}`}></div>
                        <span className="text-sm font-medium">{model.name}</span>
                      </div>
                      <Badge variant="outline" className="text-xs">{model.type}</Badge>
                    </div>
                    <div className="flex gap-1">
                      <Button
                        size="sm"
                        variant={model.status === 'active' ? 'default' : 'outline'}
                        onClick={() => handleModelStatusChange(model.id, model.status === 'active' ? 'standby' : 'active')}
                      >
                        {model.status === 'active' ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                      </Button>
                    </div>
                  </Card>
                ))}
              </div>
            )}

            {activePanel === 'memory' && (
              <div className="p-4 space-y-4">
                <h3 className="font-medium">Memory Contexts</h3>
                <div className="space-y-2">
                  <div className="border rounded p-3">
                    <div className="text-sm font-medium mb-1">Current File Context</div>
                    <div className="text-xs text-muted-foreground">File: {currentFile}</div>
                    <div className="text-xs text-muted-foreground">Scopes: Global, Local, Nested</div>
                  </div>
                  <div className="border rounded p-3">
                    <div className="text-sm font-medium mb-1">Project Context</div>
                    <div className="text-xs text-muted-foreground">Files: {fileStructure.length} items</div>
                    <div className="text-xs text-muted-foreground">Dependencies: React, TypeScript</div>
                  </div>
                </div>
              </div>
            )}

            {activePanel === 'agents' && (
              <div className="p-4 space-y-4">
                <h3 className="font-medium">AI Agents</h3>
                {agents.map((agent) => (
                  <Card key={agent.id} className="p-3">
                    <div className="flex items-center justify-between mb-2">
                      <div className="flex items-center gap-2">
                        <div className={`w-2 h-2 rounded-full ${getStatusColor(agent.status)}`}></div>
                        <span className="text-sm font-medium">{agent.name}</span>
                      </div>
                      <Badge variant="secondary" className="text-xs">{agent.type}</Badge>
                    </div>
                    <div className="text-xs text-muted-foreground mb-2">
                      Status: {agent.status}
                    </div>
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => handleAgentStatusChange(agent.id, agent.status === 'active' ? 'standby' : 'active')}
                    >
                      {agent.status === 'active' ? 'Deactivate' : 'Activate'}
                    </Button>
                  </Card>
                ))}
              </div>
            )}
          </ScrollArea>
        </div>

        {/* Main Content Area */}
        <div className="flex-1 flex flex-col">
          {/* Editor Area */}
          <div className="flex-1 bg-background border-r">
            <div className="h-8 bg-secondary/10 border-b flex items-center px-4">
              <span className="text-sm">{currentFile}</span>
            </div>
            <div className="p-4 h-full">
              <Textarea
                value={fileContent}
                onChange={(e) => setFileContent(e.target.value)}
                className="w-full h-full font-mono text-sm resize-none"
                placeholder="Write your code here..."
              />
            </div>
          </div>
        </div>

        {/* AI Assistant Panel */}
        <div className="w-80 bg-primary/5 flex flex-col">
          <div className="p-4 border-b">
            <h3 className="font-medium flex items-center gap-2">
              <MessageSquare className="h-4 w-4" />
              AI Assistant
            </h3>
          </div>
          
          <ScrollArea className="flex-1 p-4">
            <div className="space-y-3">
              {chatMessages.map((message) => (
                <div
                  key={message.id}
                  className={`p-3 rounded-lg ${
                    message.sender === 'user' 
                      ? 'bg-primary text-primary-foreground ml-4' 
                      : 'bg-secondary mr-4'
                  }`}
                >
                  <div className="text-sm">{message.text}</div>
                  <div className="text-xs opacity-70 mt-1">
                    {new Date(message.timestamp).toLocaleTimeString()}
                  </div>
                </div>
              ))}
            </div>
          </ScrollArea>

          <div className="p-4 border-t">
            <div className="flex gap-2">
              <Input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Ask your AI assistant..."
                onKeyPress={(e) => e.key === 'Enter' && handleSendMessage()}
              />
              <Button size="icon" onClick={handleSendMessage}>
                <Send className="h-4 w-4" />
              </Button>
            </div>
          </div>
        </div>
      </div>

      {/* Status Bar */}
      <div className="h-6 bg-accent/10 border-t flex items-center justify-between px-4">
        <div className="flex items-center gap-4 text-xs">
          <div className="flex items-center gap-1">
            <GitBranch className="h-3 w-3" />
            <span>main</span>
          </div>
          <div className="flex items-center gap-1">
            <CircleDot className="h-3 w-3" />
            <span>TypeScript</span>
          </div>
        </div>
        <div className="flex items-center gap-4 text-xs">
          <span>Active Models: {models.filter(m => m.status === 'active').length}</span>
          <span>Active Agents: {agents.filter(a => a.status === 'active').length}</span>
        </div>
      </div>
    </div>
  );
};