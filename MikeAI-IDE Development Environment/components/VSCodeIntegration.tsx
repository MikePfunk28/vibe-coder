import React, { useState, useEffect } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './ui/card';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { Badge } from './ui/badge';
import { ScrollArea } from './ui/scroll-area';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from './ui/dialog';
import { 
  Monitor, 
  Play, 
  Square, 
  FolderOpen, 
  Settings, 
  ExternalLink,
  Maximize2,
  Minimize2,
  RefreshCw,
  Terminal,
  FileText,
  GitBranch
} from 'lucide-react';
import { aiService } from '../services/aiService';

interface VSCodeSession {
  sessionId: string;
  workspacePath: string;
  status: 'active' | 'loading' | 'error' | 'stopped';
  port: number;
  startTime: string;
  agentIntegration: boolean;
}

export const VSCodeIntegration: React.FC = () => {
  const [sessions, setSessions] = useState<VSCodeSession[]>([]);
  const [isCreateSessionOpen, setIsCreateSessionOpen] = useState(false);
  const [newWorkspacePath, setNewWorkspacePath] = useState('');
  const [selectedSession, setSelectedSession] = useState<VSCodeSession | null>(null);
  const [isEmbedded, setIsEmbedded] = useState(false);

  useEffect(() => {
    loadSessions();
    const interval = setInterval(loadSessions, 10000); // Update every 10 seconds
    return () => clearInterval(interval);
  }, []);

  const loadSessions = async () => {
    try {
      const sessionsData = await aiService.getVSCodeSessions();
      const enhancedSessions = sessionsData.map(session => ({
        ...session,
        startTime: session.startTime || new Date().toISOString(),
        agentIntegration: true // Assume all sessions have agent integration
      }));
      setSessions(enhancedSessions);
    } catch (error) {
      console.error('Failed to load VS Code sessions:', error);
    }
  };

  const createSession = async () => {
    if (!newWorkspacePath.trim()) return;

    try {
      const session = await aiService.openVSCodeWorkspace(newWorkspacePath);
      await loadSessions();
      setIsCreateSessionOpen(false);
      setNewWorkspacePath('');
    } catch (error) {
      console.error('Failed to create VS Code session:', error);
    }
  };

  const closeSession = async (sessionId: string) => {
    try {
      await aiService.closeVSCodeSession(sessionId);
      await loadSessions();
      if (selectedSession?.sessionId === sessionId) {
        setSelectedSession(null);
      }
    } catch (error) {
      console.error('Failed to close VS Code session:', error);
    }
  };

  const openInNewWindow = (session: VSCodeSession) => {
    window.open(`http://localhost:${session.port}`, '_blank');
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'active': return 'bg-green-500';
      case 'loading': return 'bg-yellow-500';
      case 'error': return 'bg-red-500';
      case 'stopped': return 'bg-gray-400';
      default: return 'bg-gray-400';
    }
  };

  return (
    <div className="w-full h-full space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">VS Code Integration</h2>
          <p className="text-muted-foreground">Manage VS Code instances with AI agent integration</p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" onClick={loadSessions}>
            <RefreshCw className="h-4 w-4 mr-2" />
            Refresh
          </Button>
          <Dialog open={isCreateSessionOpen} onOpenChange={setIsCreateSessionOpen}>
            <DialogTrigger asChild>
              <Button>
                <Play className="h-4 w-4 mr-2" />
                New Session
              </Button>
            </DialogTrigger>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>Create VS Code Session</DialogTitle>
                <DialogDescription>
                  Launch a new VS Code instance with AI agent integration
                </DialogDescription>
              </DialogHeader>
              <div className="space-y-4">
                <div>
                  <label className="text-sm font-medium">Workspace Path</label>
                  <Input
                    value={newWorkspacePath}
                    onChange={(e) => setNewWorkspacePath(e.target.value)}
                    placeholder="Enter workspace path or leave empty for new workspace..."
                  />
                </div>
                <Button onClick={createSession} className="w-full">
                  <Play className="h-4 w-4 mr-2" />
                  Launch VS Code
                </Button>
              </div>
            </DialogContent>
          </Dialog>
        </div>
      </div>

      {/* Sessions Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {sessions.map((session) => (
          <Card key={session.sessionId} className={selectedSession?.sessionId === session.sessionId ? 'ring-2 ring-primary' : ''}>
            <CardHeader>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <Monitor className="h-5 w-5" />
                  <div>
                    <CardTitle className="text-lg">VS Code Session</CardTitle>
                    <CardDescription>
                      {session.workspacePath || 'New Workspace'}
                    </CardDescription>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <div className={`w-3 h-3 rounded-full ${getStatusColor(session.status)}`}></div>
                  <Badge variant="outline">{session.status}</Badge>
                </div>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              {/* Session Info */}
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div>
                  <span className="font-medium">Port:</span>
                  <span className="ml-2 text-muted-foreground">{session.port}</span>
                </div>
                <div>
                  <span className="font-medium">Session ID:</span>
                  <span className="ml-2 text-muted-foreground font-mono text-xs">
                    {session.sessionId.slice(0, 8)}...
                  </span>
                </div>
                <div>
                  <span className="font-medium">Started:</span>
                  <span className="ml-2 text-muted-foreground">
                    {new Date(session.startTime).toLocaleTimeString()}
                  </span>
                </div>
                <div>
                  <span className="font-medium">AI Integration:</span>
                  <Badge variant={session.agentIntegration ? 'default' : 'secondary'} className="ml-2 text-xs">
                    {session.agentIntegration ? 'Active' : 'Disabled'}
                  </Badge>
                </div>
              </div>

              {/* Actions */}
              <div className="flex gap-2">
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => openInNewWindow(session)}
                  disabled={session.status !== 'active'}
                >
                  <ExternalLink className="h-3 w-3 mr-1" />
                  Open
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => setSelectedSession(session)}
                  disabled={session.status !== 'active'}
                >
                  <Maximize2 className="h-3 w-3 mr-1" />
                  Embed
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => closeSession(session.sessionId)}
                >
                  <Square className="h-3 w-3 mr-1" />
                  Stop
                </Button>
              </div>

              {/* Embedded VS Code */}
              {selectedSession?.sessionId === session.sessionId && isEmbedded && (
                <div className="border rounded-lg overflow-hidden">
                  <div className="bg-muted p-2 flex items-center justify-between">
                    <span className="text-sm font-medium">Embedded VS Code</span>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => setIsEmbedded(false)}
                    >
                      <Minimize2 className="h-3 w-3" />
                    </Button>
                  </div>
                  <iframe
                    src={`http://localhost:${session.port}`}
                    className="w-full h-96 border-0"
                    title="VS Code"
                  />
                </div>
              )}
            </CardContent>
          </Card>
        ))}
      </div>

      {/* Empty State */}
      {sessions.length === 0 && (
        <Card>
          <CardContent className="flex flex-col items-center justify-center h-64">
            <Monitor className="h-12 w-12 text-muted-foreground mb-4" />
            <h3 className="text-lg font-medium mb-2">No VS Code Sessions</h3>
            <p className="text-muted-foreground text-center mb-4">
              Launch your first VS Code session with AI agent integration
            </p>
            <Button onClick={() => setIsCreateSessionOpen(true)}>
              <Play className="h-4 w-4 mr-2" />
              Launch VS Code
            </Button>
          </CardContent>
        </Card>
      )}

      {/* AI Integration Features */}
      <Card>
        <CardHeader>
          <CardTitle>AI Integration Features</CardTitle>
          <CardDescription>Available AI features in VS Code sessions</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            <div className="border rounded-lg p-4">
              <div className="flex items-center gap-2 mb-2">
                <Terminal className="h-4 w-4" />
                <span className="font-medium">AI Terminal</span>
              </div>
              <p className="text-sm text-muted-foreground">
                AI-powered terminal with command suggestions and automation
              </p>
            </div>

            <div className="border rounded-lg p-4">
              <div className="flex items-center gap-2 mb-2">
                <FileText className="h-4 w-4" />
                <span className="font-medium">Code Generation</span>
              </div>
              <p className="text-sm text-muted-foreground">
                Real-time code generation and completion using multiple AI models
              </p>
            </div>

            <div className="border rounded-lg p-4">
              <div className="flex items-center gap-2 mb-2">
                <GitBranch className="h-4 w-4" />
                <span className="font-medium">Smart Git</span>
              </div>
              <p className="text-sm text-muted-foreground">
                AI-assisted Git operations with intelligent commit messages
              </p>
            </div>

            <div className="border rounded-lg p-4">
              <div className="flex items-center gap-2 mb-2">
                <Settings className="h-4 w-4" />
                <span className="font-medium">Agent Communication</span>
              </div>
              <p className="text-sm text-muted-foreground">
                Direct communication with AI agents through VS Code interface
              </p>
            </div>

            <div className="border rounded-lg p-4">
              <div className="flex items-center gap-2 mb-2">
                <Monitor className="h-4 w-4" />
                <span className="font-medium">Context Awareness</span>
              </div>
              <p className="text-sm text-muted-foreground">
                Full project context understanding with memory persistence
              </p>
            </div>

            <div className="border rounded-lg p-4">
              <div className="flex items-center gap-2 mb-2">
                <RefreshCw className="h-4 w-4" />
                <span className="font-medium">Continuous Learning</span>
              </div>
              <p className="text-sm text-muted-foreground">
                Agents learn from your coding patterns and preferences
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Session Management */}
      {selectedSession && (
        <Card>
          <CardHeader>
            <CardTitle>Session Management</CardTitle>
            <CardDescription>Manage the selected VS Code session</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <span className="font-medium">Embedded View</span>
                <Button
                  variant="outline"
                  onClick={() => setIsEmbedded(!isEmbedded)}
                  disabled={selectedSession.status !== 'active'}
                >
                  {isEmbedded ? <Minimize2 className="h-4 w-4 mr-2" /> : <Maximize2 className="h-4 w-4 mr-2" />}
                  {isEmbedded ? 'Minimize' : 'Embed'}
                </Button>
              </div>

              <div className="flex items-center justify-between">
                <span className="font-medium">External Window</span>
                <Button
                  variant="outline"
                  onClick={() => openInNewWindow(selectedSession)}
                  disabled={selectedSession.status !== 'active'}
                >
                  <ExternalLink className="h-4 w-4 mr-2" />
                  Open in New Window
                </Button>
              </div>

              <div className="flex items-center justify-between">
                <span className="font-medium">Session Control</span>
                <Button
                  variant="destructive"
                  onClick={() => closeSession(selectedSession.sessionId)}
                >
                  <Square className="h-4 w-4 mr-2" />
                  Stop Session
                </Button>
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
};