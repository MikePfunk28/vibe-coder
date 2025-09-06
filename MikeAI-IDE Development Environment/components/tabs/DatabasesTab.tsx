import React from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '../ui/card';
import { Badge } from '../ui/badge';
import { Database } from 'lucide-react';

export const DatabasesTab: React.FC = () => {
  return (
    <div className="grid gap-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Database className="h-5 w-5" />
            Functional Database Implementation
          </CardTitle>
          <CardDescription>
            Working database system with Supabase backend and KV storage
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid md:grid-cols-3 gap-4">
            <div className="border rounded-lg p-4">
              <h4 className="font-semibold mb-2 text-primary">Supabase KV Store</h4>
              <p className="text-sm text-muted-foreground mb-3">
                Key-value storage with JSON support for flexible data structures.
              </p>
              <div className="space-y-1">
                <Badge variant="default" className="text-xs">✓ Active</Badge>
                <Badge variant="outline" className="text-xs">AI Models</Badge>
                <Badge variant="outline" className="text-xs">Agent Data</Badge>
                <Badge variant="outline" className="text-xs">Memory Contexts</Badge>
              </div>
            </div>
            
            <div className="border rounded-lg p-4">
              <h4 className="font-semibold mb-2 text-secondary-foreground">API Endpoints</h4>
              <p className="text-sm text-muted-foreground mb-3">
                RESTful API with full CRUD operations for all data types.
              </p>
              <div className="space-y-1">
                <Badge variant="default" className="text-xs">✓ Implemented</Badge>
                <Badge variant="secondary" className="text-xs">Models API</Badge>
                <Badge variant="secondary" className="text-xs">Agents API</Badge>
                <Badge variant="secondary" className="text-xs">Memory API</Badge>
              </div>
            </div>
            
            <div className="border rounded-lg p-4">
              <h4 className="font-semibold mb-2 text-accent-foreground">Real-time Updates</h4>
              <p className="text-sm text-muted-foreground mb-3">
                Live data synchronization between frontend and backend.
              </p>
              <div className="space-y-1">
                <Badge variant="default" className="text-xs">✓ Working</Badge>
                <Badge variant="outline" className="text-xs">Status Updates</Badge>
                <Badge variant="outline" className="text-xs">Chat Messages</Badge>
                <Badge variant="outline" className="text-xs">Context Changes</Badge>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Data Structure Implementation</CardTitle>
          <CardDescription>Current data organization and storage patterns</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="space-y-6">
            <div className="border rounded-lg p-4">
              <h5 className="font-semibold mb-3 text-primary">AI Models Storage</h5>
              <div className="bg-muted p-3 rounded text-sm font-mono">
                <div>Key: "ai_models"</div>
                <div>Value: Array&lt;AIModel&gt;</div>
                <div className="mt-2 text-muted-foreground">
                  • id, name, type, provider, status<br/>
                  • capabilities[], resourceUsage<br/>
                  • lastUpdated timestamp
                </div>
              </div>
            </div>

            <div className="border rounded-lg p-4">
              <h5 className="font-semibold mb-3 text-primary">Agent Data Storage</h5>
              <div className="bg-muted p-3 rounded text-sm font-mono">
                <div>Key: "agents"</div>
                <div>Value: Array&lt;Agent&gt;</div>
                <div className="mt-2 text-muted-foreground">
                  • id, name, type, status<br/>
                  • capabilities[], currentTask<br/>
                  • assignedModel, lastActivity
                </div>
              </div>
            </div>

            <div className="border rounded-lg p-4">
              <h5 className="font-semibold mb-3 text-primary">Memory Context Storage</h5>
              <div className="bg-muted p-3 rounded text-sm font-mono">
                <div>Key: "file_context_&lt;base64(filePath)&gt;"</div>
                <div>Value: MemoryContext</div>
                <div className="mt-2 text-muted-foreground">
                  • filePath, scopes (global, builtin, nested, local)<br/>
                  • embedding[], lastUpdated<br/>
                  • Vector search ready
                </div>
              </div>
            </div>

            <div className="border rounded-lg p-4">
              <h5 className="font-semibold mb-3 text-primary">Communication History</h5>
              <div className="bg-muted p-3 rounded text-sm font-mono">
                <div>Key: "agent_communications"</div>
                <div>Value: Array&lt;Communication&gt;</div>
                <div className="mt-2 text-muted-foreground">
                  • fromAgent, toAgent, message<br/>
                  • protocol (ANP/ACP/MCP/A2A)<br/>
                  • timestamp, communicationId
                </div>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};