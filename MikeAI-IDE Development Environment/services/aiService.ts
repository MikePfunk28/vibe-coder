import { projectId, publicAnonKey } from '../utils/supabase/info';

const API_BASE = `https://${projectId}.supabase.co/functions/v1/make-server-0c4ad0e5`;

export interface AIModel {
  id: string;
  name: string;
  type: 'code' | 'reasoning' | 'chat' | 'embedding';
  provider: 'ollama' | 'lmstudio' | 'cloud' | 'local';
  status: 'active' | 'loading' | 'error' | 'standby';
  capabilities: string[];
  resourceUsage?: {
    cpu: number;
    memory: number;
    gpu?: number;
  };
  lastUpdated?: string;
}

export interface Agent {
  id: string;
  name: string;
  type: 'code' | 'research' | 'analysis' | 'learning' | 'medical' | 'workflow' | 'mcp-builder';
  status: 'active' | 'working' | 'standby' | 'error' | 'learning';
  currentTask?: string;
  capabilities: string[];
  specializations?: string[];
  protocols?: ('ANP' | 'ACP' | 'MCP' | 'A2A')[];
  learningMetrics?: {
    successRate: number;
    tasksCompleted: number;
    improvementScore: number;
    knowledgeBase: number;
    isImproving: boolean;
  };
  assignedModel?: string;
  lastActivity?: string;
  resourceUsage?: {
    cpu: number;
    memory: number;
    gpu?: number;
  };
}

export interface Workflow {
  id: string;
  name: string;
  description: string;
  framework: 'huggingface' | 'langchain' | 'pocketflow' | 'custom';
  steps: WorkflowStep[];
  status: 'draft' | 'active' | 'completed' | 'error';
  assignedAgents: string[];
  createdAt: string;
  lastRun?: string;
  successRate: number;
}

export interface WorkflowStep {
  id: string;
  name: string;
  type: 'prompt' | 'model' | 'tool' | 'condition' | 'loop';
  config: Record<string, any>;
  dependencies: string[];
}

export interface WorkflowExecution {
  id: string;
  workflowId: string;
  status: 'running' | 'completed' | 'failed' | 'paused';
  startTime: string;
  endTime?: string;
  steps: ExecutionStep[];
  metrics: ExecutionMetrics;
}

export interface ExecutionStep {
  stepId: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  startTime?: string;
  endTime?: string;
  output?: any;
  error?: string;
}

export interface ExecutionMetrics {
  totalSteps: number;
  completedSteps: number;
  failedSteps: number;
  executionTime: number;
  resourceUsage: {
    cpu: number;
    memory: number;
    gpu?: number;
  };
}

export interface ResearchItem {
  id: string;
  title: string;
  source: string;
  content: string;
  tags: string[];
  extractedWorkflows: string[];
  relevanceScore: number;
  createdAt: string;
  lastAnalyzed?: string;
}

export interface PromptTemplate {
  id: string;
  name: string;
  category: 'zero-shot' | 'few-shot' | 'chain-of-thought' | 'reasoning' | 'deep-reasoning';
  template: string;
  parameters: PromptParameter[];
  examples: PromptExample[];
  performance: {
    successRate: number;
    avgResponseTime: number;
    usageCount: number;
  };
  isAsync: boolean;
  createdAt: string;
  lastUsed?: string;
}

export interface PromptParameter {
  name: string;
  type: 'string' | 'number' | 'boolean' | 'array';
  required: boolean;
  description: string;
  defaultValue?: any;
}

export interface PromptExample {
  input: Record<string, any>;
  expectedOutput: string;
  actualOutput?: string;
  score?: number;
  timestamp?: string;
}

export interface KnowledgeItem {
  id: string;
  title: string;
  content: string;
  category: string;
  tags: string[];
  embedding?: number[];
  relevanceScore: number;
  lastAccessed: string;
  createdAt: string;
  source?: string;
}

export interface MedicalConsultation {
  id: string;
  patientId?: string;
  symptoms: string[];
  diagnosis: string[];
  recommendations: string[];
  confidence: number;
  timestamp: string;
  followUp?: string;
  agentId: string;
}

export interface MemoryContext {
  id: string;
  filePath?: string;
  scopes: {
    global: Record<string, any>;
    builtin: Record<string, any>;
    nested: Record<string, any>;
    local: Record<string, any>;
  };
  embedding?: number[];
  lastUpdated: string;
}

class AIService {
  private async makeRequest(endpoint: string, options: RequestInit = {}) {
    const response = await fetch(`${API_BASE}${endpoint}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${publicAnonKey}`,
        ...options.headers,
      },
    });

    if (!response.ok) {
      throw new Error(`API request failed: ${response.statusText}`);
    }

    return response.json();
  }

  // Model Management
  async getModels(): Promise<AIModel[]> {
    const result = await this.makeRequest('/models');
    return result.models || [];
  }

  async addModel(model: Omit<AIModel, 'id' | 'lastUpdated'>): Promise<AIModel[]> {
    const result = await this.makeRequest('/models', {
      method: 'POST',
      body: JSON.stringify({ model }),
    });
    return result.models;
  }

  async updateModelStatus(id: string, status: AIModel['status']): Promise<AIModel[]> {
    const result = await this.makeRequest(`/models/${id}/status`, {
      method: 'PUT',
      body: JSON.stringify({ status }),
    });
    return result.models;
  }

  // Agent Management
  async getAgents(): Promise<Agent[]> {
    const result = await this.makeRequest('/agents');
    return result.agents || [];
  }

  async createAgent(agent: Omit<Agent, 'id' | 'status' | 'lastActivity'>): Promise<Agent> {
    const result = await this.makeRequest('/agents', {
      method: 'POST',
      body: JSON.stringify(agent),
    });
    return result.agent;
  }

  async updateAgentStatus(id: string, status: Agent['status']): Promise<Agent[]> {
    const result = await this.makeRequest(`/agents/${id}/status`, {
      method: 'PUT',
      body: JSON.stringify({ status }),
    });
    return result.agents;
  }

  async sendAgentMessage(fromAgent: string, toAgent: string, message: string, protocol: string) {
    return this.makeRequest('/agents/communicate', {
      method: 'POST',
      body: JSON.stringify({ fromAgent, toAgent, message, protocol }),
    });
  }

  // Memory Management
  async getFileContext(filePath: string): Promise<MemoryContext | null> {
    const result = await this.makeRequest(`/memory/file-contexts/${encodeURIComponent(filePath)}`);
    return result.context;
  }

  async saveFileContext(filePath: string, scopes: MemoryContext['scopes'], embedding?: number[]) {
    return this.makeRequest('/memory/file-contexts', {
      method: 'POST',
      body: JSON.stringify({ filePath, scopes, embedding }),
    });
  }

  async getAllContexts(): Promise<MemoryContext[]> {
    const result = await this.makeRequest('/memory/contexts');
    return result.contexts || [];
  }

  // Project State
  async getProjectState() {
    const result = await this.makeRequest('/project/state');
    return result.projectState;
  }

  async saveProjectState(state: any) {
    return this.makeRequest('/project/state', {
      method: 'POST',
      body: JSON.stringify(state),
    });
  }

  // Chat Interface
  async sendChatMessage(message: string, agentId?: string, context?: any) {
    return this.makeRequest('/chat', {
      method: 'POST',
      body: JSON.stringify({ message, agentId, context }),
    });
  }

  // Analytics
  async getUsageAnalytics() {
    const result = await this.makeRequest('/analytics/usage');
    return result.usage;
  }

  // Workflow Management
  async getWorkflows(): Promise<Workflow[]> {
    const result = await this.makeRequest('/workflows');
    return result.workflows || [];
  }

  async createWorkflow(workflow: Omit<Workflow, 'id' | 'createdAt' | 'successRate'>): Promise<Workflow> {
    const result = await this.makeRequest('/workflows', {
      method: 'POST',
      body: JSON.stringify(workflow),
    });
    return result.workflow;
  }

  async executeWorkflow(workflowId: string, parameters?: Record<string, any>): Promise<WorkflowExecution> {
    const result = await this.makeRequest(`/workflows/${workflowId}/execute`, {
      method: 'POST',
      body: JSON.stringify({ parameters }),
    });
    return result.execution;
  }

  async getWorkflowExecution(executionId: string): Promise<WorkflowExecution> {
    const result = await this.makeRequest(`/workflows/executions/${executionId}`);
    return result.execution;
  }

  // Research Management
  async getResearchItems(): Promise<ResearchItem[]> {
    const result = await this.makeRequest('/research');
    return result.research || [];
  }

  async addResearchItem(research: Omit<ResearchItem, 'id' | 'createdAt' | 'relevanceScore'>): Promise<ResearchItem> {
    const result = await this.makeRequest('/research', {
      method: 'POST',
      body: JSON.stringify(research),
    });
    return result.research;
  }

  async analyzeResearch(researchId: string): Promise<{ workflows: string[], insights: string[] }> {
    const result = await this.makeRequest(`/research/${researchId}/analyze`, {
      method: 'POST',
    });
    return result.analysis;
  }

  async convertResearchToWorkflow(researchId: string, framework: Workflow['framework']): Promise<Workflow> {
    const result = await this.makeRequest(`/research/${researchId}/convert-workflow`, {
      method: 'POST',
      body: JSON.stringify({ framework }),
    });
    return result.workflow;
  }

  // Prompt Management
  async getPromptTemplates(): Promise<PromptTemplate[]> {
    const result = await this.makeRequest('/prompts');
    return result.prompts || [];
  }

  async createPromptTemplate(prompt: Omit<PromptTemplate, 'id' | 'createdAt' | 'performance'>): Promise<PromptTemplate> {
    const result = await this.makeRequest('/prompts', {
      method: 'POST',
      body: JSON.stringify(prompt),
    });
    return result.prompt;
  }

  async executePrompt(promptId: string, parameters: Record<string, any>, isAsync: boolean = false): Promise<any> {
    const result = await this.makeRequest(`/prompts/${promptId}/execute`, {
      method: 'POST',
      body: JSON.stringify({ parameters, isAsync }),
    });
    return result.response;
  }

  async analyzePromptPerformance(promptId: string): Promise<{ insights: string[], suggestions: string[] }> {
    const result = await this.makeRequest(`/prompts/${promptId}/analyze`, {
      method: 'POST',
    });
    return result.analysis;
  }

  async chainPrompts(promptIds: string[], parameters: Record<string, any>[]): Promise<any> {
    const result = await this.makeRequest('/prompts/chain', {
      method: 'POST',
      body: JSON.stringify({ promptIds, parameters }),
    });
    return result.response;
  }

  // Knowledge Management
  async getKnowledgeItems(): Promise<KnowledgeItem[]> {
    const result = await this.makeRequest('/knowledge');
    return result.knowledge || [];
  }

  async addKnowledgeItem(knowledge: Omit<KnowledgeItem, 'id' | 'createdAt' | 'lastAccessed' | 'relevanceScore'>): Promise<KnowledgeItem> {
    const result = await this.makeRequest('/knowledge', {
      method: 'POST',
      body: JSON.stringify(knowledge),
    });
    return result.knowledge;
  }

  async searchKnowledge(query: string, category?: string): Promise<KnowledgeItem[]> {
    const result = await this.makeRequest('/knowledge/search', {
      method: 'POST',
      body: JSON.stringify({ query, category }),
    });
    return result.results;
  }

  async updateKnowledgeEmbedding(knowledgeId: string): Promise<void> {
    await this.makeRequest(`/knowledge/${knowledgeId}/embedding`, {
      method: 'PUT',
    });
  }

  // Medical Assistant
  async getMedicalConsultations(): Promise<MedicalConsultation[]> {
    const result = await this.makeRequest('/medical/consultations');
    return result.consultations || [];
  }

  async createMedicalConsultation(consultation: Omit<MedicalConsultation, 'id' | 'timestamp'>): Promise<MedicalConsultation> {
    const result = await this.makeRequest('/medical/consultations', {
      method: 'POST',
      body: JSON.stringify(consultation),
    });
    return result.consultation;
  }

  async analyzeMedicalSymptoms(symptoms: string[]): Promise<{ diagnosis: string[], confidence: number, recommendations: string[] }> {
    const result = await this.makeRequest('/medical/analyze-symptoms', {
      method: 'POST',
      body: JSON.stringify({ symptoms }),
    });
    return result.analysis;
  }

  async checkDrugInteractions(medications: string[]): Promise<{ interactions: any[], warnings: string[] }> {
    const result = await this.makeRequest('/medical/drug-interactions', {
      method: 'POST',
      body: JSON.stringify({ medications }),
    });
    return result.analysis;
  }

  // Protocol Communication
  async sendProtocolMessage(protocol: 'ANP' | 'ACP' | 'MCP' | 'A2A', fromAgent: string, toAgent: string, message: any): Promise<void> {
    await this.makeRequest('/protocols/send', {
      method: 'POST',
      body: JSON.stringify({ protocol, fromAgent, toAgent, message }),
    });
  }

  async getProtocolStatistics(): Promise<Record<string, number>> {
    const result = await this.makeRequest('/protocols/statistics');
    return result.statistics;
  }

  async negotiateResources(agentId: string, resources: string[], priority: number): Promise<{ allocated: string[], denied: string[] }> {
    const result = await this.makeRequest('/protocols/anp/negotiate', {
      method: 'POST',
      body: JSON.stringify({ agentId, resources, priority }),
    });
    return result.negotiation;
  }

  // MCP Agent Builder
  async createMCPServer(config: { name: string, tools: any[], capabilities: string[] }): Promise<{ serverId: string, endpoint: string }> {
    const result = await this.makeRequest('/mcp/create-server', {
      method: 'POST',
      body: JSON.stringify(config),
    });
    return result.server;
  }

  async createMCPClient(serverId: string): Promise<{ clientId: string, connection: any }> {
    const result = await this.makeRequest('/mcp/create-client', {
      method: 'POST',
      body: JSON.stringify({ serverId }),
    });
    return result.client;
  }

  async getMCPTools(): Promise<any[]> {
    const result = await this.makeRequest('/mcp/tools');
    return result.tools || [];
  }

  // Agent Benchmarking and Learning
  async benchmarkAgent(agentId: string, tasks: string[]): Promise<{ scores: number[], overallScore: number, improvements: string[] }> {
    const result = await this.makeRequest(`/agents/${agentId}/benchmark`, {
      method: 'POST',
      body: JSON.stringify({ tasks }),
    });
    return result.benchmark;
  }

  async updateAgentLearning(agentId: string, feedback: { task: string, success: boolean, feedback: string }): Promise<void> {
    await this.makeRequest(`/agents/${agentId}/learning`, {
      method: 'POST',
      body: JSON.stringify(feedback),
    });
  }

  async getAgentInsights(agentId: string): Promise<{ patterns: string[], recommendations: string[], trends: any[] }> {
    const result = await this.makeRequest(`/agents/${agentId}/insights`);
    return result.insights;
  }

  // VS Code Integration
  async openVSCodeWorkspace(workspacePath: string): Promise<{ sessionId: string, port: number }> {
    const result = await this.makeRequest('/vscode/open-workspace', {
      method: 'POST',
      body: JSON.stringify({ workspacePath }),
    });
    return result.session;
  }

  async getVSCodeSessions(): Promise<{ sessionId: string, workspacePath: string, status: string, port: number }[]> {
    const result = await this.makeRequest('/vscode/sessions');
    return result.sessions || [];
  }

  async closeVSCodeSession(sessionId: string): Promise<void> {
    await this.makeRequest(`/vscode/sessions/${sessionId}`, {
      method: 'DELETE',
    });
  }

  // Initialize default models and agents
  async initializeDefaults() {
    try {
      const models = await this.getModels();
      if (models.length === 0) {
        const defaultModels: Omit<AIModel, 'id' | 'lastUpdated'>[] = [
          {
            name: 'Qwen 2.5 Coder',
            type: 'code',
            provider: 'ollama',
            status: 'standby',
            capabilities: ['code-completion', 'code-generation', 'debugging'],
          },
          {
            name: 'Llama 3.2 11B',
            type: 'reasoning',
            provider: 'ollama',
            status: 'standby',
            capabilities: ['reasoning', 'analysis', 'problem-solving'],
          },
          {
            name: 'Gemini Pro',
            type: 'chat',
            provider: 'cloud',
            status: 'standby',
            capabilities: ['chat', 'documentation', 'explanation'],
          },
        ];

        for (const model of defaultModels) {
          await this.addModel(model);
        }
      }

      const agents = await this.getAgents();
      if (agents.length === 0) {
        const defaultAgents: Omit<Agent, 'id' | 'status' | 'lastActivity'>[] = [
          {
            name: 'Code Agent',
            type: 'code',
            capabilities: ['code-generation', 'completion', 'refactoring'],
            specializations: ['typescript', 'react', 'node.js'],
            protocols: ['A2A', 'MCP'],
          },
          {
            name: 'Research Agent',
            type: 'research',
            capabilities: ['documentation-lookup', 'api-reference', 'best-practices'],
            specializations: ['academic-papers', 'technical-docs', 'api-documentation'],
            protocols: ['A2A', 'ACP'],
          },
          {
            name: 'Analysis Agent',
            type: 'analysis',
            capabilities: ['quality-assessment', 'security-scan', 'performance'],
            specializations: ['code-quality', 'security-analysis', 'performance-optimization'],
            protocols: ['A2A', 'ANP'],
          },
          {
            name: 'Learning Agent',
            type: 'learning',
            capabilities: ['pattern-recognition', 'user-preferences', 'optimization'],
            specializations: ['machine-learning', 'user-behavior', 'system-optimization'],
            protocols: ['A2A', 'MCP', 'ACP'],
          },
          {
            name: 'Medical Assistant',
            type: 'medical',
            capabilities: ['diagnosis', 'treatment-planning', 'drug-interactions'],
            specializations: ['general-medicine', 'pharmacology', 'differential-diagnosis'],
            protocols: ['A2A', 'MCP'],
          },
          {
            name: 'Workflow Builder',
            type: 'workflow',
            capabilities: ['process-automation', 'task-orchestration', 'optimization'],
            specializations: ['langchain', 'huggingface', 'pocketflow'],
            protocols: ['A2A', 'ACP', 'ANP'],
          },
          {
            name: 'MCP Builder Agent',
            type: 'mcp-builder',
            capabilities: ['mcp-server-creation', 'tool-integration', 'protocol-design'],
            specializations: ['mcp-protocol', 'server-architecture', 'tool-development'],
            protocols: ['MCP', 'A2A'],
          },
        ];

        for (const agent of defaultAgents) {
          await this.createAgent(agent);
        }
      }
    } catch (error) {
      console.error('Failed to initialize defaults:', error);
    }
  }
}

export const aiService = new AIService();