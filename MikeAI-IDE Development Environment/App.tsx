import React, { useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './components/ui/tabs';
import { Badge } from './components/ui/badge';
import { Brain, Database, Users, Monitor } from 'lucide-react';
import { IDEInterface } from './components/IDEInterface';
import { MemoryViewer } from './components/MemoryViewer';
import { AgentDashboard } from './components/AgentDashboard';
import { AgentHub } from './components/AgentHub';
import { VSCodeIntegration } from './components/VSCodeIntegration';
import { OverviewTab } from './components/tabs/OverviewTab';
import { ArchitectureTab } from './components/tabs/ArchitectureTab';
import { DatabasesTab } from './components/tabs/DatabasesTab';
import { AIModelsTab } from './components/tabs/AIModelsTab';
import { UIDesignTab } from './components/tabs/UIDesignTab';
import { IntegrationTab } from './components/tabs/IntegrationTab';

export default function App() {
  const [activeTab, setActiveTab] = useState('ide-prototype');

  return (
    <div className="min-h-screen bg-background">
      <div className="border-b bg-card">
        <div className="container mx-auto px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-primary rounded-lg">
              <Brain className="h-6 w-6 text-primary-foreground" />
            </div>
            <div>
              <h1 className="text-2xl font-bold text-foreground">MikeAI-IDE</h1>
              <p className="text-sm text-muted-foreground">Functional AI-Powered Development Environment</p>
            </div>
            <div className="ml-auto flex items-center gap-2">
              <Badge variant="secondary">v1.0.0-functional</Badge>
              <Badge variant="outline">VS Code Ready</Badge>
            </div>
          </div>
        </div>
      </div>

      <div className="container mx-auto px-6 py-6">
        <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
          <TabsList className="grid w-full grid-cols-10">
            <TabsTrigger value="agent-hub">Agent Hub</TabsTrigger>
            <TabsTrigger value="vscode-integration">VS Code</TabsTrigger>
            <TabsTrigger value="ide-prototype">IDE Prototype</TabsTrigger>
            <TabsTrigger value="memory-system">Memory System</TabsTrigger>
            <TabsTrigger value="agent-dashboard">Agent Dashboard</TabsTrigger>
            <TabsTrigger value="overview">Overview</TabsTrigger>
            <TabsTrigger value="architecture">Architecture</TabsTrigger>
            <TabsTrigger value="databases">Databases</TabsTrigger>
            <TabsTrigger value="ai-models">AI Models</TabsTrigger>
            <TabsTrigger value="integration">Integration</TabsTrigger>
          </TabsList>

          <TabsContent value="agent-hub" className="mt-6">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Users className="h-5 w-5" />
                  Comprehensive AI Agent Hub
                </CardTitle>
                <CardDescription>
                  Single pane of glass for all AI agent operations, learning, workflows, research, and protocol communication
                </CardDescription>
              </CardHeader>
              <CardContent className="p-0">
                <AgentHub />
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="vscode-integration" className="mt-6">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Monitor className="h-5 w-5" />
                  VS Code Integration
                </CardTitle>
                <CardDescription>
                  Windowed VS Code instances with full AI agent integration and seamless workflow
                </CardDescription>
              </CardHeader>
              <CardContent className="p-0">
                <VSCodeIntegration />
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="ide-prototype" className="mt-6">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Monitor className="h-5 w-5" />
                  Functional IDE Prototype
                </CardTitle>
                <CardDescription>
                  Working prototype of MikeAI-IDE with functional AI features, memory management, and agent coordination
                </CardDescription>
              </CardHeader>
              <CardContent className="p-0">
                <IDEInterface />
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="memory-system" className="mt-6">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Database className="h-5 w-5" />
                  Memory Management System
                </CardTitle>
                <CardDescription>
                  Advanced memory system with context tracking, vector embeddings, and semantic search
                </CardDescription>
              </CardHeader>
              <CardContent className="p-0">
                <MemoryViewer />
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="agent-dashboard" className="mt-6">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Users className="h-5 w-5" />
                  AI Agent Dashboard
                </CardTitle>
                <CardDescription>
                  Manage AI agents, communication protocols, and workflow orchestration
                </CardDescription>
              </CardHeader>
              <CardContent className="p-0">
                <AgentDashboard />
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="overview" className="mt-6">
            <OverviewTab />
          </TabsContent>

          <TabsContent value="architecture" className="mt-6">
            <ArchitectureTab />
          </TabsContent>

          <TabsContent value="databases" className="mt-6">
            <DatabasesTab />
          </TabsContent>

          <TabsContent value="ai-models" className="mt-6">
            <AIModelsTab />
          </TabsContent>

          <TabsContent value="ui-design" className="mt-6">
            <UIDesignTab />
          </TabsContent>

          <TabsContent value="integration" className="mt-6">
            <IntegrationTab />
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}