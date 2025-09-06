// Supabase configuration
export const projectId = process.env.REACT_APP_SUPABASE_PROJECT_ID || 'your-project-id';
export const publicAnonKey = process.env.REACT_APP_SUPABASE_ANON_KEY || 'your-anon-key';
export const supabaseUrl = `https://${projectId}.supabase.co`;

// Database table names
export const TABLES = {
  AGENTS: 'agents',
  WORKFLOWS: 'workflows',
  RESEARCH: 'research_items',
  PROMPTS: 'prompt_templates',
  KNOWLEDGE: 'knowledge_items',
  MEDICAL: 'medical_consultations',
  MEMORY: 'memory_contexts',
  MODELS: 'ai_models',
  COMMUNICATIONS: 'agent_communications',
  EXECUTIONS: 'workflow_executions'
} as const;

// API endpoints
export const API_ENDPOINTS = {
  AGENTS: '/agents',
  WORKFLOWS: '/workflows',
  RESEARCH: '/research',
  PROMPTS: '/prompts',
  KNOWLEDGE: '/knowledge',
  MEDICAL: '/medical',
  MEMORY: '/memory',
  MODELS: '/models',
  PROTOCOLS: '/protocols',
  MCP: '/mcp',
  VSCODE: '/vscode'
} as const;