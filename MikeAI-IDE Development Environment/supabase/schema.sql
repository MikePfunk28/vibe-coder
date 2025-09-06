-- MikeAI-IDE Development Environment Database Schema
-- This file contains all the necessary tables and functions for the comprehensive AI Agent Hub

-- Enable necessary extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- Agents table
CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('code', 'research', 'analysis', 'learning', 'medical', 'workflow', 'mcp-builder')),
    status TEXT NOT NULL DEFAULT 'standby' CHECK (status IN ('active', 'working', 'standby', 'error', 'learning')),
    capabilities TEXT[] DEFAULT '{}',
    specializations TEXT[] DEFAULT '{}',
    protocols TEXT[] DEFAULT '{}',
    learning_metrics JSONB DEFAULT '{
        "successRate": 0,
        "tasksCompleted": 0,
        "improvementScore": 0,
        "knowledgeBase": 0,
        "isImproving": false
    }',
    current_task TEXT,
    assigned_model TEXT,
    last_activity TIMESTAMP WITH TIME ZONE,
    resource_usage JSONB DEFAULT '{
        "cpu": 0,
        "memory": 0,
        "gpu": 0
    }',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Workflows table
CREATE TABLE IF NOT EXISTS workflows (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name TEXT NOT NULL,
    description TEXT,
    framework TEXT NOT NULL CHECK (framework IN ('huggingface', 'langchain', 'pocketflow', 'custom')),
    steps JSONB DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'active', 'completed', 'error')),
    assigned_agents TEXT[] DEFAULT '{}',
    success_rate DECIMAL(5,2) DEFAULT 0.0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_run TIMESTAMP WITH TIME ZONE
);

-- Workflow executions table
CREATE TABLE IF NOT EXISTS workflow_executions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    workflow_id UUID REFERENCES workflows(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'completed', 'failed', 'paused')),
    start_time TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    end_time TIMESTAMP WITH TIME ZONE,
    steps JSONB DEFAULT '[]',
    metrics JSONB DEFAULT '{
        "totalSteps": 0,
        "completedSteps": 0,
        "failedSteps": 0,
        "executionTime": 0,
        "resourceUsage": {"cpu": 0, "memory": 0, "gpu": 0}
    }',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Research items table
CREATE TABLE IF NOT EXISTS research_items (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT[] DEFAULT '{}',
    extracted_workflows TEXT[] DEFAULT '{}',
    relevance_score DECIMAL(5,2) DEFAULT 0.0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_analyzed TIMESTAMP WITH TIME ZONE
);

-- Prompt templates table
CREATE TABLE IF NOT EXISTS prompt_templates (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('zero-shot', 'few-shot', 'chain-of-thought', 'reasoning', 'deep-reasoning')),
    template TEXT NOT NULL,
    parameters JSONB DEFAULT '[]',
    examples JSONB DEFAULT '[]',
    performance JSONB DEFAULT '{
        "successRate": 0,
        "avgResponseTime": 0,
        "usageCount": 0
    }',
    is_async BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_used TIMESTAMP WITH TIME ZONE
);

-- Knowledge items table with vector embeddings
CREATE TABLE IF NOT EXISTS knowledge_items (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL,
    tags TEXT[] DEFAULT '{}',
    embedding vector(1536), -- OpenAI embedding dimension
    relevance_score DECIMAL(5,2) DEFAULT 0.0,
    source TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_accessed TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Medical consultations table
CREATE TABLE IF NOT EXISTS medical_consultations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id TEXT,
    symptoms TEXT[] DEFAULT '{}',
    diagnosis TEXT[] DEFAULT '{}',
    recommendations TEXT[] DEFAULT '{}',
    confidence DECIMAL(5,2) DEFAULT 0.0,
    follow_up TEXT,
    agent_id UUID REFERENCES agents(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Memory contexts table
CREATE TABLE IF NOT EXISTS memory_contexts (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    file_path TEXT,
    scopes JSONB NOT NULL DEFAULT '{
        "global": {},
        "builtin": {},
        "nested": {},
        "local": {}
    }',
    embedding vector(1536),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- AI models table
CREATE TABLE IF NOT EXISTS ai_models (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('code', 'reasoning', 'chat', 'embedding')),
    provider TEXT NOT NULL CHECK (provider IN ('ollama', 'lmstudio', 'cloud', 'local')),
    status TEXT NOT NULL DEFAULT 'standby' CHECK (status IN ('active', 'loading', 'error', 'standby')),
    capabilities TEXT[] DEFAULT '{}',
    resource_usage JSONB DEFAULT '{
        "cpu": 0,
        "memory": 0,
        "gpu": 0
    }',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Agent communications table
CREATE TABLE IF NOT EXISTS agent_communications (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    from_agent TEXT NOT NULL,
    to_agent TEXT NOT NULL,
    message TEXT NOT NULL,
    protocol TEXT NOT NULL CHECK (protocol IN ('ANP', 'ACP', 'MCP', 'A2A')),
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- VS Code sessions table
CREATE TABLE IF NOT EXISTS vscode_sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id TEXT UNIQUE NOT NULL,
    workspace_path TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'loading', 'error', 'stopped')),
    port INTEGER NOT NULL,
    agent_integration BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_activity TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_agents_type ON agents(type);
CREATE INDEX IF NOT EXISTS idx_agents_status ON agents(status);
CREATE INDEX IF NOT EXISTS idx_workflows_status ON workflows(status);
CREATE INDEX IF NOT EXISTS idx_workflows_framework ON workflows(framework);
CREATE INDEX IF NOT EXISTS idx_research_tags ON research_items USING GIN(tags);
CREATE INDEX IF NOT EXISTS idx_knowledge_category ON knowledge_items(category);
CREATE INDEX IF NOT EXISTS idx_knowledge_tags ON knowledge_items USING GIN(tags);
CREATE INDEX IF NOT EXISTS idx_knowledge_embedding ON knowledge_items USING ivfflat (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_memory_file_path ON memory_contexts(file_path);
CREATE INDEX IF NOT EXISTS idx_memory_embedding ON memory_contexts USING ivfflat (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_communications_protocol ON agent_communications(protocol);
CREATE INDEX IF NOT EXISTS idx_communications_created_at ON agent_communications(created_at);

-- Create updated_at trigger function
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create triggers for updated_at
CREATE TRIGGER update_agents_updated_at BEFORE UPDATE ON agents FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_workflows_updated_at BEFORE UPDATE ON workflows FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_memory_contexts_updated_at BEFORE UPDATE ON memory_contexts FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_ai_models_updated_at BEFORE UPDATE ON ai_models FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Create RLS (Row Level Security) policies
ALTER TABLE agents ENABLE ROW LEVEL SECURITY;
ALTER TABLE workflows ENABLE ROW LEVEL SECURITY;
ALTER TABLE research_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE prompt_templates ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowledge_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE medical_consultations ENABLE ROW LEVEL SECURITY;
ALTER TABLE memory_contexts ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai_models ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_communications ENABLE ROW LEVEL SECURITY;
ALTER TABLE vscode_sessions ENABLE ROW LEVEL SECURITY;

-- Create policies (allow all operations for authenticated users)
CREATE POLICY "Allow all operations for authenticated users" ON agents FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON workflows FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON research_items FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON prompt_templates FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON knowledge_items FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON medical_consultations FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON memory_contexts FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON ai_models FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON agent_communications FOR ALL USING (auth.role() = 'authenticated');
CREATE POLICY "Allow all operations for authenticated users" ON vscode_sessions FOR ALL USING (auth.role() = 'authenticated');

-- Create functions for vector similarity search
CREATE OR REPLACE FUNCTION search_knowledge_by_embedding(
    query_embedding vector(1536),
    match_threshold float DEFAULT 0.8,
    match_count int DEFAULT 10
)
RETURNS TABLE (
    id uuid,
    title text,
    content text,
    category text,
    tags text[],
    similarity float
)
LANGUAGE sql STABLE
AS $$
    SELECT
        knowledge_items.id,
        knowledge_items.title,
        knowledge_items.content,
        knowledge_items.category,
        knowledge_items.tags,
        1 - (knowledge_items.embedding <=> query_embedding) AS similarity
    FROM knowledge_items
    WHERE 1 - (knowledge_items.embedding <=> query_embedding) > match_threshold
    ORDER BY knowledge_items.embedding <=> query_embedding
    LIMIT match_count;
$$;

CREATE OR REPLACE FUNCTION search_memory_by_embedding(
    query_embedding vector(1536),
    match_threshold float DEFAULT 0.8,
    match_count int DEFAULT 10
)
RETURNS TABLE (
    id uuid,
    file_path text,
    scopes jsonb,
    similarity float
)
LANGUAGE sql STABLE
AS $$
    SELECT
        memory_contexts.id,
        memory_contexts.file_path,
        memory_contexts.scopes,
        1 - (memory_contexts.embedding <=> query_embedding) AS similarity
    FROM memory_contexts
    WHERE memory_contexts.embedding IS NOT NULL
    AND 1 - (memory_contexts.embedding <=> query_embedding) > match_threshold
    ORDER BY memory_contexts.embedding <=> query_embedding
    LIMIT match_count;
$$;

-- Insert default data
INSERT INTO agents (name, type, capabilities, specializations, protocols) VALUES
('Code Agent', 'code', ARRAY['code-generation', 'completion', 'refactoring'], ARRAY['typescript', 'react', 'node.js'], ARRAY['A2A', 'MCP']),
('Research Agent', 'research', ARRAY['documentation-lookup', 'api-reference', 'best-practices'], ARRAY['academic-papers', 'technical-docs'], ARRAY['A2A', 'ACP']),
('Analysis Agent', 'analysis', ARRAY['quality-assessment', 'security-scan', 'performance'], ARRAY['code-quality', 'security-analysis'], ARRAY['A2A', 'ANP']),
('Learning Agent', 'learning', ARRAY['pattern-recognition', 'user-preferences', 'optimization'], ARRAY['machine-learning', 'user-behavior'], ARRAY['A2A', 'MCP', 'ACP']),
('Medical Assistant', 'medical', ARRAY['diagnosis', 'treatment-planning', 'drug-interactions'], ARRAY['general-medicine', 'pharmacology'], ARRAY['A2A', 'MCP']),
('Workflow Builder', 'workflow', ARRAY['process-automation', 'task-orchestration', 'optimization'], ARRAY['langchain', 'huggingface'], ARRAY['A2A', 'ACP', 'ANP']),
('MCP Builder Agent', 'mcp-builder', ARRAY['mcp-server-creation', 'tool-integration', 'protocol-design'], ARRAY['mcp-protocol', 'server-architecture'], ARRAY['MCP', 'A2A'])
ON CONFLICT DO NOTHING;

INSERT INTO ai_models (name, type, provider, capabilities) VALUES
('Qwen 2.5 Coder', 'code', 'ollama', ARRAY['code-completion', 'code-generation', 'debugging']),
('Llama 3.2 11B', 'reasoning', 'ollama', ARRAY['reasoning', 'analysis', 'problem-solving']),
('Gemini Pro', 'chat', 'cloud', ARRAY['chat', 'documentation', 'explanation']),
('OpenAI GPT-4', 'reasoning', 'cloud', ARRAY['reasoning', 'analysis', 'code-review']),
('Claude 3.5 Sonnet', 'code', 'cloud', ARRAY['code-generation', 'refactoring', 'explanation'])
ON CONFLICT DO NOTHING;