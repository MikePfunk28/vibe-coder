import React from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '../ui/card';
import { Badge } from '../ui/badge';
import { Separator } from '../ui/separator';
import { Target, Zap, Bot, Database, Workflow } from 'lucide-react';

export const OverviewTab: React.FC = () => {
  return (
    <div className="grid gap-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Target className="h-5 w-5" />
            Functional Prototype Overview
          </CardTitle>
          <CardDescription>
            Working implementation of MikeAI-IDE with real functionality backed by Supabase
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid md:grid-cols-2 gap-4">
            <div>
              <h4 className="font-semibold mb-2">Core Foundation</h4>
              <ul className="text-sm space-y-1 text-muted-foreground">
                <li>• Working VS Code-like interface</li>
                <li>• Functional AI model management</li>
                <li>• Real-time agent communication</li>
                <li>• Database-backed memory system</li>
              </ul>
            </div>
            <div>
              <h4 className="font-semibold mb-2">Advanced Features</h4>
              <ul className="text-sm space-y-1 text-muted-foreground">
                <li>• Multi-agent workflow orchestration</li>
                <li>• Context-aware memory tracking</li>
                <li>• Protocol-based communication</li>
                <li>• Modular VS Code integration ready</li>
              </ul>
            </div>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Zap className="h-5 w-5" />
            Working Features Demonstration
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid md:grid-cols-3 gap-4">
            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Bot className="h-4 w-4 text-primary" />
                <h4 className="font-semibold">AI Model Management</h4>
              </div>
              <p className="text-sm text-muted-foreground">
                Real model status tracking, activation/deactivation, and resource monitoring with database persistence.
              </p>
              <div className="space-y-1">
                <Badge variant="outline" className="text-xs">Status Control</Badge>
                <Badge variant="outline" className="text-xs">Resource Tracking</Badge>
                <Badge variant="outline" className="text-xs">Model Coordination</Badge>
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Database className="h-4 w-4 text-primary" />
                <h4 className="font-semibold">Memory System</h4>
              </div>
              <p className="text-sm text-muted-foreground">
                Working context tracking with file scope management and persistent storage via Supabase.
              </p>
              <div className="space-y-1">
                <Badge variant="outline" className="text-xs">Context Storage</Badge>
                <Badge variant="outline" className="text-xs">Scope Tracking</Badge>
                <Badge variant="outline" className="text-xs">Vector Search</Badge>
              </div>
            </div>

            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Workflow className="h-4 w-4 text-primary" />
                <h4 className="font-semibold">Agent Workflows</h4>
              </div>
              <p className="text-sm text-muted-foreground">
                Functional agent communication with protocol support and task management.
              </p>
              <div className="space-y-1">
                <Badge variant="outline" className="text-xs">ANP/ACP/MCP/A2A</Badge>
                <Badge variant="outline" className="text-xs">Task Management</Badge>
                <Badge variant="outline" className="text-xs">Communication</Badge>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>VS Code Integration Readiness</CardTitle>
          <CardDescription>How this prototype can be integrated with VS Code OSS</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            <div className="grid md:grid-cols-2 gap-6">
              <div>
                <h4 className="font-semibold mb-3">Component Architecture</h4>
                <ul className="text-sm space-y-2 text-muted-foreground">
                  <li>• <strong>Modular Components:</strong> Each AI feature is a separate React component</li>
                  <li>• <strong>Service Layer:</strong> Clean API abstraction for all AI operations</li>
                  <li>• <strong>Database Ready:</strong> Supabase backend handles all data persistence</li>
                  <li>• <strong>Event Driven:</strong> Component communication via standard React patterns</li>
                </ul>
              </div>
              
              <div>
                <h4 className="font-semibold mb-3">Integration Points</h4>
                <ul className="text-sm space-y-2 text-muted-foreground">
                  <li>• <strong>Webview Panels:</strong> Each component can be embedded as VS Code webview</li>
                  <li>• <strong>Extension API:</strong> Service layer provides clean interface for VS Code extensions</li>
                  <li>• <strong>File System:</strong> Memory system hooks into VS Code's file watching</li>
                  <li>• <strong>Command Palette:</strong> Agent actions exposed as VS Code commands</li>
                </ul>
              </div>
            </div>
            
            <Separator />
            
            <div>
              <h4 className="font-semibold mb-3">Implementation Strategy</h4>
              <div className="grid md:grid-cols-3 gap-4">
                <div className="border rounded-lg p-3 bg-primary/5">
                  <h5 className="font-medium mb-2">Phase 1: Extension Development</h5>
                  <p className="text-sm text-muted-foreground">
                    Package components as VS Code extensions using the extension API
                  </p>
                </div>
                
                <div className="border rounded-lg p-3 bg-secondary/5">
                  <h5 className="font-medium mb-2">Phase 2: Core Integration</h5>
                  <p className="text-sm text-muted-foreground">
                    Integrate directly into VS Code fork with custom panels and menus
                  </p>
                </div>
                
                <div className="border rounded-lg p-3 bg-accent/5">
                  <h5 className="font-medium mb-2">Phase 3: Deep Integration</h5>
                  <p className="text-sm text-muted-foreground">
                    Full integration with editor features, IntelliSense, and debugging
                  </p>
                </div>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};