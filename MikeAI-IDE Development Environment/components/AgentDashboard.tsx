import React, { useState, useEffect } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './ui/tabs';
import { Badge } from './ui/badge';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select';
import { ScrollArea } from './ui/scroll-area';
import { Separator } from './ui/separator';
import { 
  Bot, 
  Brain, 
  Code, 
  Search, 
  Lightbulb, 
  Play, 
  Pause, 
  MessageSquare, 
  Network,
  Activity,
  Settings,
  Plus
} from 'lucide-react';
import { aiService, Agent } from '../services/aiService';

interface AgentCommunication {
  id: string;
  fromAgent: string;
  toAgent: string;
  message: string;
  protocol: 'ANP' | 'ACP' | 'MCP' | 'A2A';
  timestamp: string;
}

interface AgentTask {
  id: string;
  agentId: string;
  task: string;
  status: 'pending' | 'active' | 'completed' | 'failed';
  priority: 'low' | 'medium' | 'high';
  createdAt: string;
}

export const AgentDashboard: React.FC = () => {
  const [agents, setAgents] = useState<Agent[]>([]);
  const [communications, setCommunications] = useState<AgentCommunication[]>([]);
  const [tasks, setTasks] = useState<AgentTask[]>([]);
  const [selectedAgent, setSelectedAgent] = useState<Agent | null>(null);
  const [newMessage, setNewMessage] = useState('');
  const [selectedProtocol, setSelectedProtocol] = useState<'ANP' | 'ACP' | 'MCP' | 'A2A'>('A2A');
  const [targetAgent, setTargetAgent] = useState('');

  useEffect(() => {
    loadAgentData();
    // Simulate some initial communications and tasks
    setCommunications([
      {
        id: '1',
        fromAgent: 'Code Agent',
        toAgent: 'Analysis Agent',
        message: 'Please review the function for optimization opportunities',
        protocol: 'A2A',
        timestamp: new Date().toISOString()
      },
      {
        id: '2',
        fromAgent: 'Research Agent',
        toAgent: 'Learning Agent',
        message: 'Found new best practice pattern for error handling',
        protocol: 'MCP',
        timestamp: new Date(Date.now() - 300000).toISOString()
      }
    ]);

    setTasks([
      {
        id: '1',
        agentId: 'code-agent',
        task: 'Generate unit tests for App.tsx',
        status: 'active',
        priority: 'high',
        createdAt: new Date().toISOString()
      },
      {
        id: '2',
        agentId: 'analysis-agent',
        task: 'Perform security scan on authentication module',
        status: 'pending',
        priority: 'medium',
        createdAt: new Date(Date.now() - 600000).toISOString()
      }
    ]);
  }, []);

  const loadAgentData = async () => {
    try {
      const agentsData = await aiService.getAgents();
      setAgents(agentsData);
      if (agentsData.length > 0 && !selectedAgent) {
        setSelectedAgent(agentsData[0]);
      }
    } catch (error) {
      console.error('Failed to load agents:', error);
    }
  };

  const handleStatusChange = async (agentId: string, status: Agent['status']) => {
    try {
      const updatedAgents = await aiService.updateAgentStatus(agentId, status);
      setAgents(updatedAgents);
      if (selectedAgent?.id === agentId) {
        setSelectedAgent(updatedAgents.find(a => a.id === agentId) || null);
      }
    } catch (error) {
      console.error('Failed to update agent status:', error);
    }
  };

  const sendMessage = async () => {
    if (!selectedAgent || !targetAgent || !newMessage.trim()) return;

    try {
      await aiService.sendAgentMessage(selectedAgent.name, targetAgent, newMessage, selectedProtocol);
      
      const newComm: AgentCommunication = {
        id: Date.now().toString(),
        fromAgent: selectedAgent.name,
        toAgent: targetAgent,
        message: newMessage,
        protocol: selectedProtocol,
        timestamp: new Date().toISOString()
      };
      
      setCommunications(prev => [newComm, ...prev]);
      setNewMessage('');
    } catch (error) {
      console.error('Failed to send message:', error);
    }
  };

  const getAgentIcon = (type: string) => {
    switch (type) {
      case 'code': return Code;
      case 'research': return Search;
      case 'analysis': return Brain;
      case 'learning': return Lightbulb;
      default: return Bot;
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'active': return 'bg-green-500';
      case 'working': return 'bg-blue-500';
      case 'standby': return 'bg-yellow-500';
      case 'error': return 'bg-red-500';
      default: return 'bg-gray-400';
    }
  };

  const getProtocolColor = (protocol: string) => {
    switch (protocol) {
      case 'ANP': return 'bg-blue-100 text-blue-800';
      case 'ACP': return 'bg-green-100 text-green-800';
      case 'MCP': return 'bg-purple-100 text-purple-800';
      case 'A2A': return 'bg-orange-100 text-orange-800';
      default: return 'bg-gray-100 text-gray-800';
    }
  };

  return (
    <div className="w-full h-full">
      <Tabs defaultValue="overview" className="w-full h-full">
        <TabsList className="grid w-full grid-cols-4">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="communication">Communication</TabsTrigger>
          <TabsTrigger value="tasks">Tasks</TabsTrigger>
          <TabsTrigger value="protocols">Protocols</TabsTrigger>
        </TabsList>

        <TabsContent value="overview" className="space-y-4">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Card>
              <CardHeader>
                <CardTitle>Agent Status</CardTitle>
                <CardDescription>Current status of all AI agents</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-3">
                  {agents.map((agent) => {
                    const IconComponent = getAgentIcon(agent.type);
                    return (
                      <div
                        key={agent.id}
                        className={`p-3 border rounded-lg cursor-pointer hover:bg-accent ${
                          selectedAgent?.id === agent.id ? 'bg-accent' : ''
                        }`}
                        onClick={() => setSelectedAgent(agent)}
                      >
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-3">
                            <IconComponent className="h-5 w-5" />
                            <div>
                              <div className="font-medium">{agent.name}</div>
                              <div className="text-sm text-muted-foreground">{agent.type}</div>
                            </div>
                          </div>
                          <div className="flex items-center gap-2">
                            <div className={`w-2 h-2 rounded-full ${getStatusColor(agent.status)}`}></div>
                            <Badge variant="outline">{agent.status}</Badge>
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={(e) => {
                                e.stopPropagation();
                                handleStatusChange(agent.id, agent.status === 'active' ? 'standby' : 'active');
                              }}
                            >
                              {agent.status === 'active' ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                            </Button>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Agent Details</CardTitle>
                <CardDescription>
                  {selectedAgent ? `Details for ${selectedAgent.name}` : 'Select an agent to view details'}
                </CardDescription>
              </CardHeader>
              <CardContent>
                {selectedAgent ? (
                  <div className="space-y-4">
                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <label className="text-sm font-medium">Type</label>
                        <div className="text-sm text-muted-foreground">{selectedAgent.type}</div>
                      </div>
                      <div>
                        <label className="text-sm font-medium">Status</label>
                        <div className="text-sm text-muted-foreground">{selectedAgent.status}</div>
                      </div>
                    </div>

                    <div>
                      <label className="text-sm font-medium">Capabilities</label>
                      <div className="flex flex-wrap gap-1 mt-1">
                        {selectedAgent.capabilities.map((capability) => (
                          <Badge key={capability} variant="secondary" className="text-xs">
                            {capability}
                          </Badge>
                        ))}
                      </div>
                    </div>

                    {selectedAgent.currentTask && (
                      <div>
                        <label className="text-sm font-medium">Current Task</label>
                        <div className="text-sm text-muted-foreground">{selectedAgent.currentTask}</div>
                      </div>
                    )}

                    <div>
                      <label className="text-sm font-medium">Last Activity</label>
                      <div className="text-sm text-muted-foreground">
                        {selectedAgent.lastActivity 
                          ? new Date(selectedAgent.lastActivity).toLocaleString()
                          : 'No recent activity'
                        }
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="h-48 flex items-center justify-center text-muted-foreground">
                    Select an agent to view its details
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Agent Performance</CardTitle>
              <CardDescription>Performance metrics and activity overview</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-4 gap-4">
                <div className="text-center">
                  <div className="text-2xl font-bold">{agents.filter(a => a.status === 'active').length}</div>
                  <div className="text-sm text-muted-foreground">Active Agents</div>
                </div>
                <div className="text-center">
                  <div className="text-2xl font-bold">{communications.length}</div>
                  <div className="text-sm text-muted-foreground">Communications</div>
                </div>
                <div className="text-center">
                  <div className="text-2xl font-bold">{tasks.filter(t => t.status === 'active').length}</div>
                  <div className="text-sm text-muted-foreground">Active Tasks</div>
                </div>
                <div className="text-center">
                  <div className="text-2xl font-bold">94%</div>
                  <div className="text-sm text-muted-foreground">Success Rate</div>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="communication" className="space-y-4">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Card>
              <CardHeader>
                <CardTitle>Send Message</CardTitle>
                <CardDescription>Send a message between agents using communication protocols</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <label className="text-sm font-medium">From Agent</label>
                  <Select value={selectedAgent?.name || ''} onValueChange={(value) => {
                    const agent = agents.find(a => a.name === value);
                    setSelectedAgent(agent || null);
                  }}>
                    <SelectTrigger>
                      <SelectValue placeholder="Select source agent" />
                    </SelectTrigger>
                    <SelectContent>
                      {agents.map((agent) => (
                        <SelectItem key={agent.id} value={agent.name}>
                          {agent.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div>
                  <label className="text-sm font-medium">To Agent</label>
                  <Select value={targetAgent} onValueChange={setTargetAgent}>
                    <SelectTrigger>
                      <SelectValue placeholder="Select target agent" />
                    </SelectTrigger>
                    <SelectContent>
                      {agents.filter(a => a.name !== selectedAgent?.name).map((agent) => (
                        <SelectItem key={agent.id} value={agent.name}>
                          {agent.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div>
                  <label className="text-sm font-medium">Protocol</label>
                  <Select value={selectedProtocol} onValueChange={(value: any) => setSelectedProtocol(value)}>
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="A2A">A2A - Agent to Agent</SelectItem>
                      <SelectItem value="ANP">ANP - Agent Negotiation Protocol</SelectItem>
                      <SelectItem value="ACP">ACP - Agent Communication Protocol</SelectItem>
                      <SelectItem value="MCP">MCP - Model Communication Protocol</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div>
                  <label className="text-sm font-medium">Message</label>
                  <Input
                    value={newMessage}
                    onChange={(e) => setNewMessage(e.target.value)}
                    placeholder="Enter your message..."
                  />
                </div>

                <Button onClick={sendMessage} className="w-full">
                  <MessageSquare className="h-4 w-4 mr-2" />
                  Send Message
                </Button>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Communication History</CardTitle>
                <CardDescription>Recent inter-agent communications</CardDescription>
              </CardHeader>
              <CardContent>
                <ScrollArea className="h-96">
                  <div className="space-y-3">
                    {communications.map((comm) => (
                      <div key={comm.id} className="border rounded-lg p-3">
                        <div className="flex items-center justify-between mb-2">
                          <div className="text-sm font-medium">
                            {comm.fromAgent} → {comm.toAgent}
                          </div>
                          <Badge className={`text-xs ${getProtocolColor(comm.protocol)}`}>
                            {comm.protocol}
                          </Badge>
                        </div>
                        <div className="text-sm text-muted-foreground mb-2">
                          {comm.message}
                        </div>
                        <div className="text-xs text-muted-foreground">
                          {new Date(comm.timestamp).toLocaleString()}
                        </div>
                      </div>
                    ))}
                  </div>
                </ScrollArea>
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="tasks" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Agent Tasks</CardTitle>
              <CardDescription>Current and completed tasks assigned to agents</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-3">
                {tasks.map((task) => (
                  <div key={task.id} className="border rounded-lg p-4">
                    <div className="flex items-center justify-between mb-2">
                      <div className="font-medium">{task.task}</div>
                      <div className="flex items-center gap-2">
                        <Badge variant={task.priority === 'high' ? 'destructive' : task.priority === 'medium' ? 'default' : 'secondary'}>
                          {task.priority}
                        </Badge>
                        <Badge variant={task.status === 'active' ? 'default' : 'outline'}>
                          {task.status}
                        </Badge>
                      </div>
                    </div>
                    <div className="text-sm text-muted-foreground mb-2">
                      Assigned to: {agents.find(a => a.id === task.agentId)?.name || 'Unknown Agent'}
                    </div>
                    <div className="text-xs text-muted-foreground">
                      Created: {new Date(task.createdAt).toLocaleString()}
                    </div>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="protocols" className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Card>
              <CardHeader>
                <CardTitle>Communication Protocols</CardTitle>
                <CardDescription>Available agent communication methods</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="border rounded-lg p-3">
                  <div className="font-medium mb-2">ANP - Agent Negotiation Protocol</div>
                  <div className="text-sm text-muted-foreground mb-2">
                    Handles resource allocation and task priority negotiation between agents
                  </div>
                  <div className="flex gap-1">
                    <Badge variant="outline" className="text-xs">Priority Bidding</Badge>
                    <Badge variant="outline" className="text-xs">Resource Conflict</Badge>
                  </div>
                </div>

                <div className="border rounded-lg p-3">
                  <div className="font-medium mb-2">ACP - Agent Communication Protocol</div>
                  <div className="text-sm text-muted-foreground mb-2">
                    Standardized messaging format for inter-agent communication
                  </div>
                  <div className="flex gap-1">
                    <Badge variant="outline" className="text-xs">Message Queue</Badge>
                    <Badge variant="outline" className="text-xs">Event Driven</Badge>
                  </div>
                </div>

                <div className="border rounded-lg p-3">
                  <div className="font-medium mb-2">MCP - Model Communication Protocol</div>
                  <div className="text-sm text-muted-foreground mb-2">
                    Facilitates communication between different AI models and agents
                  </div>
                  <div className="flex gap-1">
                    <Badge variant="outline" className="text-xs">Model Discovery</Badge>
                    <Badge variant="outline" className="text-xs">Task Delegation</Badge>
                  </div>
                </div>

                <div className="border rounded-lg p-3">
                  <div className="font-medium mb-2">A2A - Agent-to-Agent</div>
                  <div className="text-sm text-muted-foreground mb-2">
                    Direct peer-to-peer communication for specialized collaboration
                  </div>
                  <div className="flex gap-1">
                    <Badge variant="outline" className="text-xs">Direct Messaging</Badge>
                    <Badge variant="outline" className="text-xs">Shared Workspace</Badge>
                  </div>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Protocol Statistics</CardTitle>
                <CardDescription>Usage statistics for communication protocols</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <span className="text-sm">A2A Messages</span>
                    <span className="text-sm font-medium">{communications.filter(c => c.protocol === 'A2A').length}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm">MCP Delegations</span>
                    <span className="text-sm font-medium">{communications.filter(c => c.protocol === 'MCP').length}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm">ANP Negotiations</span>
                    <span className="text-sm font-medium">{communications.filter(c => c.protocol === 'ANP').length}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm">ACP Events</span>
                    <span className="text-sm font-medium">{communications.filter(c => c.protocol === 'ACP').length}</span>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>
      </Tabs>
    </div>
  );
};