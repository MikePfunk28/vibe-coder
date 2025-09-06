import React from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '../ui/card';
import { Badge } from '../ui/badge';
import { Separator } from '../ui/separator';
import { Layers, Brain, Database, Network, FileCode } from 'lucide-react';

export const ArchitectureTab: React.FC = () => {
  return (
    <div className="grid gap-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Layers className="h-5 w-5" />
            Functional System Architecture
          </CardTitle>
          <CardDescription>
            Implemented architecture with working components and backend integration
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="space-y-6">
            <div className="grid gap-4">
              <div className="border rounded-lg p-4 bg-primary/5">
                <h4 className="font-semibold mb-2 text-primary">Layer 4: AI Enhancement Layer (Implemented)</h4>
                <div className="grid md:grid-cols-4 gap-2 text-sm">
                  <Badge variant="default">✓ AIService</Badge>
                  <Badge variant="default">✓ Agent Manager</Badge>
                  <Badge variant="default">✓ Memory Engine</Badge>
                  <Badge variant="default">✓ Context Tracker</Badge>
                </div>
              </div>
              
              <div className="border rounded-lg p-4 bg-secondary/5">
                <h4 className="font-semibold mb-2">Layer 3: React Components (Functional)</h4>
                <div className="grid md:grid-cols-4 gap-2 text-sm">
                  <Badge variant="default">✓ IDEInterface</Badge>
                  <Badge variant="default">✓ MemoryViewer</Badge>
                  <Badge variant="default">✓ AgentDashboard</Badge>
                  <Badge variant="default">✓ Chat Interface</Badge>
                </div>
              </div>
              
              <div className="border rounded-lg p-4 bg-accent/5">
                <h4 className="font-semibold mb-2">Layer 2: Backend Services (Active)</h4>
                <div className="grid md:grid-cols-3 gap-2 text-sm">
                  <Badge variant="default">✓ Supabase API</Badge>
                  <Badge variant="default">✓ Hono Server</Badge>
                  <Badge variant="default">✓ Database Storage</Badge>
                </div>
              </div>
              
              <div className="border rounded-lg p-4 bg-muted/5">
                <h4 className="font-semibold mb-2">Layer 1: Integration Ready</h4>
                <div className="grid md:grid-cols-5 gap-2 text-sm">
                  <Badge variant="outline">VS Code OSS</Badge>
                  <Badge variant="outline">File System</Badge>
                  <Badge variant="outline">Terminal</Badge>
                  <Badge variant="outline">Debugger</Badge>
                  <Badge variant="outline">Extensions</Badge>
                </div>
              </div>
            </div>

            <Separator />

            <div>
              <h4 className="font-semibold mb-4">Implemented Components</h4>
              <div className="grid md:grid-cols-2 gap-4">
                <div className="space-y-3">
                  <div className="border rounded-lg p-3">
                    <h5 className="font-medium flex items-center gap-2 mb-2">
                      <Brain className="h-4 w-4" />
                      AI Service (services/aiService.ts)
                    </h5>
                    <ul className="text-sm space-y-1 text-muted-foreground">
                      <li>• ✓ Model lifecycle management</li>
                      <li>• ✓ Agent creation and coordination</li>
                      <li>• ✓ Memory context operations</li>
                      <li>• ✓ Chat and communication APIs</li>
                    </ul>
                  </div>
                  
                  <div className="border rounded-lg p-3">
                    <h5 className="font-medium flex items-center gap-2 mb-2">
                      <Database className="h-4 w-4" />
                      Backend Server (Supabase Edge Functions)
                    </h5>
                    <ul className="text-sm space-y-1 text-muted-foreground">
                      <li>• ✓ RESTful API endpoints</li>
                      <li>• ✓ Data persistence and retrieval</li>
                      <li>• ✓ Real-time updates</li>
                      <li>• ✓ Cross-origin resource sharing</li>
                    </ul>
                  </div>
                </div>
                
                <div className="space-y-3">
                  <div className="border rounded-lg p-3">
                    <h5 className="font-medium flex items-center gap-2 mb-2">
                      <Network className="h-4 w-4" />
                      Component System (React Components)
                    </h5>
                    <ul className="text-sm space-y-1 text-muted-foreground">
                      <li>• ✓ IDEInterface with file editing</li>
                      <li>• ✓ Real-time agent communication</li>
                      <li>• ✓ Memory visualization and management</li>
                      <li>• ✓ Interactive AI chat interface</li>
                    </ul>
                  </div>
                  
                  <div className="border rounded-lg p-3">
                    <h5 className="font-medium flex items-center gap-2 mb-2">
                      <FileCode className="h-4 w-4" />
                      Data Models (TypeScript Interfaces)
                    </h5>
                    <ul className="text-sm space-y-1 text-muted-foreground">
                      <li>• ✓ AIModel interface with status tracking</li>
                      <li>• ✓ Agent interface with capabilities</li>
                      <li>• ✓ MemoryContext with scope management</li>
                      <li>• ✓ Communication protocol definitions</li>
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};