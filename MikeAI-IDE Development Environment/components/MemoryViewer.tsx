import React, { useState, useEffect } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './ui/tabs';
import { Badge } from './ui/badge';
import { Button } from './ui/button';
import { Progress } from './ui/progress';
import { ScrollArea } from './ui/scroll-area';
import { Database, Search, Brain, Clock, FileCode } from 'lucide-react';
import { aiService, MemoryContext } from '../services/aiService';

interface MemoryStats {
  totalContexts: number;
  activeFiles: number;
  memoryUsage: number;
  embeddingCount: number;
}

export const MemoryViewer: React.FC = () => {
  const [contexts, setContexts] = useState<MemoryContext[]>([]);
  const [stats, setStats] = useState<MemoryStats>({
    totalContexts: 0,
    activeFiles: 0,
    memoryUsage: 85,
    embeddingCount: 0
  });
  const [selectedContext, setSelectedContext] = useState<MemoryContext | null>(null);

  useEffect(() => {
    loadMemoryData();
  }, []);

  const loadMemoryData = async () => {
    try {
      const contextsData = await aiService.getAllContexts();
      setContexts(contextsData);
      setStats({
        totalContexts: contextsData.length,
        activeFiles: contextsData.filter(c => c.filePath).length,
        memoryUsage: Math.random() * 40 + 60, // Simulated
        embeddingCount: contextsData.filter(c => c.embedding).length
      });
    } catch (error) {
      console.error('Failed to load memory data:', error);
    }
  };

  const formatScope = (scope: Record<string, any>) => {
    return Object.keys(scope).length > 0 ? JSON.stringify(scope, null, 2) : 'No data';
  };

  return (
    <div className="w-full h-full">
      <Tabs defaultValue="overview" className="w-full h-full">
        <TabsList className="grid w-full grid-cols-4">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="contexts">Contexts</TabsTrigger>
          <TabsTrigger value="embeddings">Embeddings</TabsTrigger>
          <TabsTrigger value="analytics">Analytics</TabsTrigger>
        </TabsList>

        <TabsContent value="overview" className="space-y-4 h-full">
          <div className="grid grid-cols-2 gap-4">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Total Contexts</CardTitle>
                <Database className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{stats.totalContexts}</div>
                <p className="text-xs text-muted-foreground">Across all files and scopes</p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Active Files</CardTitle>
                <FileCode className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{stats.activeFiles}</div>
                <p className="text-xs text-muted-foreground">Files with context data</p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Memory Usage</CardTitle>
                <Brain className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{Math.round(stats.memoryUsage)}%</div>
                <Progress value={stats.memoryUsage} className="mt-2" />
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Vector Embeddings</CardTitle>
                <Search className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{stats.embeddingCount}</div>
                <p className="text-xs text-muted-foreground">Semantic vectors stored</p>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Memory Hierarchy</CardTitle>
              <CardDescription>Current memory organization and access patterns</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-3">
                <div className="flex items-center justify-between p-3 border rounded-lg bg-primary/5">
                  <div>
                    <div className="font-medium">Level 1: Immediate Memory</div>
                    <div className="text-sm text-muted-foreground">Active session and current file context</div>
                  </div>
                  <Badge variant="default">85%</Badge>
                </div>
                
                <div className="flex items-center justify-between p-3 border rounded-lg bg-secondary/5">
                  <div>
                    <div className="font-medium">Level 2: Short-term Memory</div>
                    <div className="text-sm text-muted-foreground">Recent files and task context</div>
                  </div>
                  <Badge variant="secondary">67%</Badge>
                </div>
                
                <div className="flex items-center justify-between p-3 border rounded-lg bg-accent/5">
                  <div>
                    <div className="font-medium">Level 3: Long-term Memory</div>
                    <div className="text-sm text-muted-foreground">Project patterns and knowledge base</div>
                  </div>
                  <Badge variant="outline">92%</Badge>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="contexts" className="h-full">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 h-full">
            <Card>
              <CardHeader>
                <CardTitle>Context List</CardTitle>
                <CardDescription>All memory contexts in the system</CardDescription>
              </CardHeader>
              <CardContent>
                <ScrollArea className="h-96">
                  <div className="space-y-2">
                    {contexts.map((context) => (
                      <div
                        key={context.id}
                        className={`p-3 border rounded-lg cursor-pointer hover:bg-accent ${
                          selectedContext?.id === context.id ? 'bg-accent' : ''
                        }`}
                        onClick={() => setSelectedContext(context)}
                      >
                        <div className="font-medium">{context.filePath || 'Global Context'}</div>
                        <div className="text-sm text-muted-foreground flex items-center gap-2">
                          <Clock className="h-3 w-3" />
                          {new Date(context.lastUpdated).toLocaleString()}
                        </div>
                      </div>
                    ))}
                  </div>
                </ScrollArea>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Context Details</CardTitle>
                <CardDescription>
                  {selectedContext ? `Details for ${selectedContext.filePath || 'context'}` : 'Select a context to view details'}
                </CardDescription>
              </CardHeader>
              <CardContent>
                {selectedContext ? (
                  <ScrollArea className="h-96">
                    <Tabs defaultValue="global" className="w-full">
                      <TabsList className="grid w-full grid-cols-4">
                        <TabsTrigger value="global">Global</TabsTrigger>
                        <TabsTrigger value="builtin">Builtin</TabsTrigger>
                        <TabsTrigger value="nested">Nested</TabsTrigger>
                        <TabsTrigger value="local">Local</TabsTrigger>
                      </TabsList>
                      
                      <TabsContent value="global">
                        <pre className="text-xs bg-muted p-3 rounded overflow-auto">
                          {formatScope(selectedContext.scopes.global)}
                        </pre>
                      </TabsContent>
                      
                      <TabsContent value="builtin">
                        <pre className="text-xs bg-muted p-3 rounded overflow-auto">
                          {formatScope(selectedContext.scopes.builtin)}
                        </pre>
                      </TabsContent>
                      
                      <TabsContent value="nested">
                        <pre className="text-xs bg-muted p-3 rounded overflow-auto">
                          {formatScope(selectedContext.scopes.nested)}
                        </pre>
                      </TabsContent>
                      
                      <TabsContent value="local">
                        <pre className="text-xs bg-muted p-3 rounded overflow-auto">
                          {formatScope(selectedContext.scopes.local)}
                        </pre>
                      </TabsContent>
                    </Tabs>
                  </ScrollArea>
                ) : (
                  <div className="h-96 flex items-center justify-center text-muted-foreground">
                    Select a context from the list to view its details
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="embeddings" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Vector Embeddings</CardTitle>
              <CardDescription>Semantic search and similarity analysis</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                <div className="grid grid-cols-3 gap-4">
                  <div className="text-center">
                    <div className="text-2xl font-bold">{stats.embeddingCount}</div>
                    <div className="text-sm text-muted-foreground">Total Vectors</div>
                  </div>
                  <div className="text-center">
                    <div className="text-2xl font-bold">768</div>
                    <div className="text-sm text-muted-foreground">Dimensions</div>
                  </div>
                  <div className="text-center">
                    <div className="text-2xl font-bold">94%</div>
                    <div className="text-sm text-muted-foreground">Similarity</div>
                  </div>
                </div>
                
                <div className="border rounded-lg p-4">
                  <h4 className="font-medium mb-3">Recent Embeddings</h4>
                  <div className="space-y-2">
                    {contexts.filter(c => c.embedding).slice(0, 5).map((context) => (
                      <div key={context.id} className="flex items-center justify-between p-2 bg-muted rounded">
                        <span className="text-sm">{context.filePath}</span>
                        <Badge variant="outline">
                          {context.embedding?.length || 0}D
                        </Badge>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="analytics" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Memory Analytics</CardTitle>
              <CardDescription>Performance metrics and usage patterns</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-6">
                <div>
                  <h4 className="font-medium mb-3">Access Patterns</h4>
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-sm">File Context Lookups</span>
                      <div className="w-32">
                        <Progress value={78} />
                      </div>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-sm">Semantic Searches</span>
                      <div className="w-32">
                        <Progress value={45} />
                      </div>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-sm">Context Updates</span>
                      <div className="w-32">
                        <Progress value={62} />
                      </div>
                    </div>
                  </div>
                </div>

                <div>
                  <h4 className="font-medium mb-3">Performance Metrics</h4>
                  <div className="grid grid-cols-2 gap-4">
                    <div className="border rounded-lg p-3">
                      <div className="text-sm text-muted-foreground">Avg. Lookup Time</div>
                      <div className="text-lg font-bold">12ms</div>
                    </div>
                    <div className="border rounded-lg p-3">
                      <div className="text-sm text-muted-foreground">Cache Hit Rate</div>
                      <div className="text-lg font-bold">94%</div>
                    </div>
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
};