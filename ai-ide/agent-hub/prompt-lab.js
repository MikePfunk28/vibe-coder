/**
 * Prompt Lab - Advanced Prompt Engineering System
 * Supports ReAct, RAG, Chain of Thought, and custom prompt patterns
 */

class PromptLab {
    constructor() {
        this.prompts = new Map();
        this.templates = new Map();
        this.chains = new Map();
        this.workflows = new Map();
        this.mcpAgent = new MCPAgent();
        this.initializeTemplates();
    }

    initializeTemplates() {
        // ReAct Template
        this.templates.set('react', {
            name: 'ReAct (Reasoning + Acting)',
            description: 'Combines reasoning and acting for complex problem solving',
            template: `You are an AI assistant that uses the ReAct (Reasoning + Acting) framework.

For each task, follow this pattern:
Thought: [Your reasoning about what to do next]
Action: [The action you want to take]
Observation: [The result of the action]

Continue this cycle until you reach a final answer.

Task: {{task}}

Let's begin:
Thought: I need to understand what the user is asking and break it down into actionable steps.`,
            variables: ['task'],
            type: 'react',
            category: 'reasoning'
        });

        // RAG Template
        this.templates.set('rag', {
            name: 'RAG (Retrieval Augmented Generation)',
            description: 'Uses retrieved context to generate accurate responses',
            template: `You are an AI assistant that uses retrieved context to provide accurate answers.

Context Information:
{{context}}

Instructions:
1. Use ONLY the information provided in the context above
2. If the context doesn't contain enough information, say so
3. Cite specific parts of the context when possible
4. Be precise and factual

Question: {{question}}

Answer based on the provided context:`,
            variables: ['context', 'question'],
            type: 'rag',
            category: 'retrieval'
        });

        // Chain of Thought Template
        this.templates.set('cot', {
            name: 'Chain of Thought',
            description: 'Step-by-step reasoning for complex problems',
            template: `You are an AI assistant that thinks step by step to solve problems.

Problem: {{problem}}

Let's think through this step by step:

Step 1: [Identify what we know]
Step 2: [Identify what we need to find]
Step 3: [Plan our approach]
Step 4: [Execute the plan]
Step 5: [Verify our answer]

Let me work through this:`,
            variables: ['problem'],
            type: 'cot',
            category: 'reasoning'
        });

        // Code Generation Template
        this.templates.set('code-gen', {
            name: 'Code Generation',
            description: 'Structured code generation with context',
            template: `You are an expert {{language}} developer. Generate high-quality, production-ready code.

Requirements:
{{requirements}}

Context:
- Language: {{language}}
- Framework: {{framework}}
- Style: {{style}}

Additional Context:
{{additional_context}}

Please provide:
1. Clean, well-commented code
2. Error handling where appropriate
3. Best practices for {{language}}
4. Brief explanation of the approach

Code:`,
            variables: ['language', 'requirements', 'framework', 'style', 'additional_context'],
            type: 'code-generation',
            category: 'development'
        });

        // Research Template
        this.templates.set('research', {
            name: 'Research Assistant',
            description: 'Comprehensive research and analysis',
            template: `You are a research assistant specializing in {{domain}}.

Research Topic: {{topic}}

Please provide a comprehensive analysis including:

1. **Overview**: Brief summary of the topic
2. **Key Concepts**: Important terms and definitions
3. **Current State**: What we know now
4. **Challenges**: Current problems or limitations
5. **Opportunities**: Potential solutions or improvements
6. **Sources**: Relevant resources for further reading

Focus Areas: {{focus_areas}}

Research Analysis:`,
            variables: ['domain', 'topic', 'focus_areas'],
            type: 'research',
            category: 'analysis'
        });

        // MCP Tool Template
        this.templates.set('mcp-tool', {
            name: 'MCP Tool Generator',
            description: 'Generate MCP server tools from specifications',
            template: `You are an MCP (Model Context Protocol) tool generator.

Tool Specification:
- Name: {{tool_name}}
- Description: {{tool_description}}
- Input Schema: {{input_schema}}
- Output Schema: {{output_schema}}
- Implementation: {{implementation_details}}

Generate a complete MCP tool implementation including:

1. **Tool Definition**: JSON schema for the tool
2. **Handler Function**: Python implementation
3. **Error Handling**: Proper error responses
4. **Documentation**: Usage examples
5. **Tests**: Basic test cases

MCP Tool Implementation:`,
            variables: ['tool_name', 'tool_description', 'input_schema', 'output_schema', 'implementation_details'],
            type: 'mcp-tool',
            category: 'integration'
        });
    }

    createPrompt(config) {
        const prompt = {
            id: this.generateId(),
            name: config.name,
            description: config.description,
            template: config.template,
            variables: config.variables || [],
            type: config.type || 'custom',
            category: config.category || 'general',
            created: new Date().toISOString(),
            updated: new Date().toISOString(),
            usage_count: 0,
            success_rate: 0,
            avg_response_time: 0,
            tags: config.tags || []
        };

        this.prompts.set(prompt.id, prompt);
        return prompt;
    }

    createPromptChain(config) {
        const chain = {
            id: this.generateId(),
            name: config.name,
            description: config.description,
            prompts: config.prompts || [], // Array of prompt IDs
            flow_type: config.flow_type || 'sequential', // sequential, parallel, conditional
            conditions: config.conditions || {}, // For conditional flows
            variables: config.variables || {},
            created: new Date().toISOString(),
            updated: new Date().toISOString()
        };

        this.chains.set(chain.id, chain);
        return chain;
    }

    async executePrompt(promptId, variables = {}) {
        const prompt = this.prompts.get(promptId);
        if (!prompt) {
            throw new Error(`Prompt ${promptId} not found`);
        }

        // Replace variables in template
        let processedTemplate = prompt.template;
        for (const [key, value] of Object.entries(variables)) {
            const regex = new RegExp(`{{${key}}}`, 'g');
            processedTemplate = processedTemplate.replace(regex, value);
        }

        // Update usage statistics
        prompt.usage_count++;
        prompt.updated = new Date().toISOString();

        const startTime = Date.now();

        try {
            // Execute the prompt (this would connect to your AI backend)
            const result = await this.executeWithBackend(processedTemplate, prompt.type);
            
            const responseTime = Date.now() - startTime;
            prompt.avg_response_time = (prompt.avg_response_time + responseTime) / 2;
            prompt.success_rate = ((prompt.success_rate * (prompt.usage_count - 1)) + 1) / prompt.usage_count;

            return {
                success: true,
                result: result,
                prompt_id: promptId,
                execution_time: responseTime,
                processed_template: processedTemplate
            };
        } catch (error) {
            const responseTime = Date.now() - startTime;
            prompt.avg_response_time = (prompt.avg_response_time + responseTime) / 2;
            prompt.success_rate = (prompt.success_rate * (prompt.usage_count - 1)) / prompt.usage_count;

            return {
                success: false,
                error: error.message,
                prompt_id: promptId,
                execution_time: responseTime
            };
        }
    }

    async executePromptChain(chainId, variables = {}) {
        const chain = this.chains.get(chainId);
        if (!chain) {
            throw new Error(`Chain ${chainId} not found`);
        }

        const results = [];
        let context = { ...variables };

        if (chain.flow_type === 'sequential') {
            for (const promptId of chain.prompts) {
                const result = await this.executePrompt(promptId, context);
                results.push(result);
                
                if (result.success) {
                    // Add result to context for next prompt
                    context[`step_${results.length}_result`] = result.result;
                } else {
                    // Stop chain on error
                    break;
                }
            }
        } else if (chain.flow_type === 'parallel') {
            const promises = chain.prompts.map(promptId => 
                this.executePrompt(promptId, context)
            );
            const parallelResults = await Promise.all(promises);
            results.push(...parallelResults);
        } else if (chain.flow_type === 'conditional') {
            // Implement conditional logic based on chain.conditions
            for (const promptId of chain.prompts) {
                const condition = chain.conditions[promptId];
                if (!condition || this.evaluateCondition(condition, context)) {
                    const result = await this.executePrompt(promptId, context);
                    results.push(result);
                    
                    if (result.success) {
                        context[`step_${results.length}_result`] = result.result;
                    }
                }
            }
        }

        return {
            chain_id: chainId,
            results: results,
            success: results.every(r => r.success),
            total_time: results.reduce((sum, r) => sum + r.execution_time, 0)
        };
    }

    createWorkflow(config) {
        const workflow = {
            id: this.generateId(),
            name: config.name,
            description: config.description,
            type: config.type || 'custom', // agent, automation, analysis, etc.
            chains: config.chains || [], // Array of chain IDs
            triggers: config.triggers || [], // Event triggers
            schedule: config.schedule || null, // Cron schedule
            input_schema: config.input_schema || {},
            output_schema: config.output_schema || {},
            created: new Date().toISOString(),
            updated: new Date().toISOString(),
            enabled: true,
            execution_count: 0,
            success_rate: 0
        };

        this.workflows.set(workflow.id, workflow);
        return workflow;
    }

    async executeWorkflow(workflowId, input = {}) {
        const workflow = this.workflows.get(workflowId);
        if (!workflow) {
            throw new Error(`Workflow ${workflowId} not found`);
        }

        if (!workflow.enabled) {
            throw new Error(`Workflow ${workflowId} is disabled`);
        }

        const startTime = Date.now();
        const results = [];

        try {
            // Execute all chains in the workflow
            for (const chainId of workflow.chains) {
                const chainResult = await this.executePromptChain(chainId, input);
                results.push(chainResult);
                
                // Pass results to next chain
                if (chainResult.success && chainResult.results.length > 0) {
                    const lastResult = chainResult.results[chainResult.results.length - 1];
                    if (lastResult.success) {
                        input.previous_result = lastResult.result;
                    }
                }
            }

            const totalTime = Date.now() - startTime;
            const success = results.every(r => r.success);

            // Update workflow statistics
            workflow.execution_count++;
            workflow.success_rate = ((workflow.success_rate * (workflow.execution_count - 1)) + (success ? 1 : 0)) / workflow.execution_count;
            workflow.updated = new Date().toISOString();

            return {
                workflow_id: workflowId,
                success: success,
                results: results,
                execution_time: totalTime,
                timestamp: new Date().toISOString()
            };

        } catch (error) {
            const totalTime = Date.now() - startTime;
            
            workflow.execution_count++;
            workflow.success_rate = (workflow.success_rate * (workflow.execution_count - 1)) / workflow.execution_count;
            workflow.updated = new Date().toISOString();

            return {
                workflow_id: workflowId,
                success: false,
                error: error.message,
                results: results,
                execution_time: totalTime,
                timestamp: new Date().toISOString()
            };
        }
    }

    async convertWorkflowToMCP(workflowId) {
        const workflow = this.workflows.get(workflowId);
        if (!workflow) {
            throw new Error(`Workflow ${workflowId} not found`);
        }

        // Generate MCP server configuration
        const mcpConfig = {
            name: workflow.name.toLowerCase().replace(/\s+/g, '-'),
            description: workflow.description,
            version: '1.0.0',
            tools: [{
                name: `execute_${workflow.name.toLowerCase().replace(/\s+/g, '_')}`,
                description: workflow.description,
                inputSchema: {
                    type: 'object',
                    properties: workflow.input_schema,
                    required: Object.keys(workflow.input_schema)
                }
            }],
            resources: [],
            prompts: []
        };

        // Generate Python MCP server code
        const serverCode = await this.generateMCPServerCode(workflow, mcpConfig);

        // Use MCP-agent to create the server
        const mcpServer = await this.mcpAgent.createServer({
            config: mcpConfig,
            code: serverCode,
            workflow_id: workflowId
        });

        return mcpServer;
    }

    async generateMCPServerCode(workflow, config) {
        const codeGenPrompt = this.templates.get('mcp-tool');
        
        const variables = {
            tool_name: config.tools[0].name,
            tool_description: config.tools[0].description,
            input_schema: JSON.stringify(config.tools[0].inputSchema, null, 2),
            output_schema: JSON.stringify({
                type: 'object',
                properties: {
                    success: { type: 'boolean' },
                    result: { type: 'string' },
                    execution_time: { type: 'number' }
                }
            }, null, 2),
            implementation_details: `Execute workflow ${workflow.id} with chains: ${workflow.chains.join(', ')}`
        };

        const result = await this.executeWithBackend(
            this.replaceVariables(codeGenPrompt.template, variables),
            'code-generation'
        );

        return result;
    }

    replaceVariables(template, variables) {
        let processed = template;
        for (const [key, value] of Object.entries(variables)) {
            const regex = new RegExp(`{{${key}}}`, 'g');
            processed = processed.replace(regex, value);
        }
        return processed;
    }

    async executeWithBackend(prompt, type) {
        // This would connect to your existing AI backend
        // For now, return a mock response
        return new Promise((resolve) => {
            setTimeout(() => {
                resolve(`Mock response for ${type} prompt: ${prompt.substring(0, 100)}...`);
            }, 1000);
        });
    }

    evaluateCondition(condition, context) {
        // Simple condition evaluation
        // In a real implementation, this would be more sophisticated
        try {
            return eval(condition.replace(/\$\{(\w+)\}/g, (match, key) => {
                return JSON.stringify(context[key]);
            }));
        } catch {
            return false;
        }
    }

    generateId() {
        return 'id_' + Math.random().toString(36).substr(2, 9) + Date.now().toString(36);
    }

    // Export/Import functionality
    exportPrompt(promptId) {
        const prompt = this.prompts.get(promptId);
        if (!prompt) return null;
        return JSON.stringify(prompt, null, 2);
    }

    importPrompt(promptJson) {
        try {
            const prompt = JSON.parse(promptJson);
            prompt.id = this.generateId(); // Generate new ID
            prompt.created = new Date().toISOString();
            prompt.updated = new Date().toISOString();
            this.prompts.set(prompt.id, prompt);
            return prompt;
        } catch (error) {
            throw new Error('Invalid prompt JSON');
        }
    }

    // Search and filter functionality
    searchPrompts(query, filters = {}) {
        const results = [];
        
        for (const [id, prompt] of this.prompts) {
            let matches = true;
            
            // Text search
            if (query) {
                const searchText = `${prompt.name} ${prompt.description} ${prompt.template}`.toLowerCase();
                matches = matches && searchText.includes(query.toLowerCase());
            }
            
            // Filter by type
            if (filters.type && prompt.type !== filters.type) {
                matches = false;
            }
            
            // Filter by category
            if (filters.category && prompt.category !== filters.category) {
                matches = false;
            }
            
            // Filter by tags
            if (filters.tags && filters.tags.length > 0) {
                const hasTag = filters.tags.some(tag => prompt.tags.includes(tag));
                matches = matches && hasTag;
            }
            
            if (matches) {
                results.push(prompt);
            }
        }
        
        return results.sort((a, b) => b.updated.localeCompare(a.updated));
    }

    // Analytics and insights
    getPromptAnalytics(promptId) {
        const prompt = this.prompts.get(promptId);
        if (!prompt) return null;

        return {
            id: promptId,
            name: prompt.name,
            usage_count: prompt.usage_count,
            success_rate: prompt.success_rate,
            avg_response_time: prompt.avg_response_time,
            created: prompt.created,
            updated: prompt.updated,
            type: prompt.type,
            category: prompt.category
        };
    }

    getOverallAnalytics() {
        const prompts = Array.from(this.prompts.values());
        const chains = Array.from(this.chains.values());
        const workflows = Array.from(this.workflows.values());

        return {
            total_prompts: prompts.length,
            total_chains: chains.length,
            total_workflows: workflows.length,
            total_executions: prompts.reduce((sum, p) => sum + p.usage_count, 0),
            avg_success_rate: prompts.reduce((sum, p) => sum + p.success_rate, 0) / prompts.length || 0,
            avg_response_time: prompts.reduce((sum, p) => sum + p.avg_response_time, 0) / prompts.length || 0,
            most_used_prompt: prompts.sort((a, b) => b.usage_count - a.usage_count)[0]?.name || 'None',
            prompt_types: [...new Set(prompts.map(p => p.type))],
            categories: [...new Set(prompts.map(p => p.category))]
        };
    }
}

// MCP Agent for building MCP servers and tools
class MCPAgent {
    constructor() {
        this.servers = new Map();
        this.tools = new Map();
    }

    async createServer(config) {
        const server = {
            id: this.generateId(),
            name: config.config.name,
            description: config.config.description,
            version: config.config.version,
            tools: config.config.tools,
            code: config.code,
            workflow_id: config.workflow_id,
            created: new Date().toISOString(),
            status: 'created'
        };

        this.servers.set(server.id, server);
        
        // Generate server files
        await this.generateServerFiles(server);
        
        return server;
    }

    async generateServerFiles(server) {
        // Generate the complete MCP server implementation
        const serverTemplate = `#!/usr/bin/env python3
"""
MCP Server: ${server.name}
Generated from workflow: ${server.workflow_id}
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional
from mcp import ClientSession, StdioServerParameters
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequest,
    CallToolResult,
    ListToolsRequest,
    ListToolsResult,
    Tool,
    TextContent
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ${server.name.replace(/-/g, '_').toUpperCase()}Server:
    def __init__(self):
        self.server = Server("${server.name}")
        self.setup_tools()
    
    def setup_tools(self):
        """Register all tools with the server"""
        ${server.tools.map(tool => `
        @self.server.call_tool()
        async def ${tool.name}(arguments: Dict[str, Any]) -> List[TextContent]:
            """${tool.description}"""
            try:
                # Validate input
                # TODO: Add proper input validation based on schema
                
                # Execute the workflow logic
                result = await self.execute_workflow(arguments)
                
                return [TextContent(
                    type="text",
                    text=json.dumps(result, indent=2)
                )]
            except Exception as e:
                logger.error(f"Error in ${tool.name}: {e}")
                return [TextContent(
                    type="text", 
                    text=json.dumps({"error": str(e)}, indent=2)
                )]
        `).join('\n')}
    
    async def execute_workflow(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the associated workflow"""
        # TODO: Implement workflow execution logic
        # This would connect to your PromptLab workflow system
        
        return {
            "success": True,
            "result": "Workflow executed successfully",
            "arguments": arguments,
            "timestamp": "$(new Date().toISOString())"
        }
    
    async def run(self):
        """Run the MCP server"""
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                InitializationOptions(
                    server_name="${server.name}",
                    server_version="${server.version}",
                    capabilities=self.server.get_capabilities(
                        notification_options=None,
                        experimental_capabilities=None,
                    ),
                ),
            )

if __name__ == "__main__":
    server = ${server.name.replace(/-/g, '_').toUpperCase()}Server()
    asyncio.run(server.run())
`;

        // Store the generated code
        server.generated_files = {
            'server.py': serverTemplate,
            'requirements.txt': 'mcp>=0.1.0\naiofiles>=0.8.0\n',
            'README.md': `# ${server.name} MCP Server\n\n${server.description}\n\nGenerated from workflow: ${server.workflow_id}\n\n## Installation\n\n\`\`\`bash\npip install -r requirements.txt\n\`\`\`\n\n## Usage\n\n\`\`\`bash\npython server.py\n\`\`\`\n`
        };

        server.status = 'generated';
        return server;
    }

    generateId() {
        return 'mcp_' + Math.random().toString(36).substr(2, 9) + Date.now().toString(36);
    }

    getServer(serverId) {
        return this.servers.get(serverId);
    }

    listServers() {
        return Array.from(this.servers.values());
    }

    async deployServer(serverId) {
        const server = this.servers.get(serverId);
        if (!server) {
            throw new Error(`Server ${serverId} not found`);
        }

        // TODO: Implement actual deployment logic
        server.status = 'deployed';
        server.deployed_at = new Date().toISOString();
        
        return server;
    }
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { PromptLab, MCPAgent };
} else {
    window.PromptLab = PromptLab;
    window.MCPAgent = MCPAgent;
}