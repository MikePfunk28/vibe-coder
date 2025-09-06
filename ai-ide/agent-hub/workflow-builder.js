/**
 * Workflow Builder - Visual workflow creation and management
 * Integrates with PromptLab for advanced prompt chaining
 */

class WorkflowBuilder {
    constructor(promptLab) {
        this.promptLab = promptLab;
        this.canvas = null;
        this.nodes = new Map();
        this.connections = new Map();
        this.selectedNode = null;
        this.draggedNode = null;
        this.isConnecting = false;
        this.connectionStart = null;
        this.zoom = 1;
        this.panX = 0;
        this.panY = 0;
        this.nodeTypes = this.initializeNodeTypes();
        this.initializeCanvas();
    }

    initializeNodeTypes() {
        return {
            'prompt': {
                name: 'Prompt Node',
                icon: 'fas fa-comment-dots',
                color: '#3b82f6',
                inputs: ['trigger'],
                outputs: ['result'],
                properties: {
                    prompt_id: { type: 'select', label: 'Prompt', options: [] },
                    variables: { type: 'object', label: 'Variables' }
                }
            },
            'chain': {
                name: 'Chain Node',
                icon: 'fas fa-link',
                color: '#8b5cf6',
                inputs: ['input'],
                outputs: ['output'],
                properties: {
                    chain_id: { type: 'select', label: 'Chain', options: [] },
                    flow_type: { type: 'select', label: 'Flow Type', options: ['sequential', 'parallel', 'conditional'] }
                }
            },
            'condition': {
                name: 'Condition Node',
                icon: 'fas fa-code-branch',
                color: '#f59e0b',
                inputs: ['input'],
                outputs: ['true', 'false'],
                properties: {
                    condition: { type: 'text', label: 'Condition', placeholder: '${result}.success === true' },
                    operator: { type: 'select', label: 'Operator', options: ['equals', 'not_equals', 'contains', 'greater_than', 'less_than'] }
                }
            },
            'transform': {
                name: 'Transform Node',
                icon: 'fas fa-exchange-alt',
                color: '#10b981',
                inputs: ['input'],
                outputs: ['output'],
                properties: {
                    transformation: { type: 'textarea', label: 'Transformation', placeholder: 'JavaScript transformation code' },
                    output_format: { type: 'select', label: 'Output Format', options: ['json', 'text', 'markdown'] }
                }
            },
            'input': {
                name: 'Input Node',
                icon: 'fas fa-sign-in-alt',
                color: '#6b7280',
                inputs: [],
                outputs: ['output'],
                properties: {
                    name: { type: 'text', label: 'Input Name' },
                    type: { type: 'select', label: 'Input Type', options: ['text', 'number', 'boolean', 'object', 'array'] },
                    required: { type: 'boolean', label: 'Required' },
                    default_value: { type: 'text', label: 'Default Value' }
                }
            },
            'output': {
                name: 'Output Node',
                icon: 'fas fa-sign-out-alt',
                color: '#6b7280',
                inputs: ['input'],
                outputs: [],
                properties: {
                    name: { type: 'text', label: 'Output Name' },
                    format: { type: 'select', label: 'Format', options: ['json', 'text', 'markdown', 'html'] }
                }
            },
            'api': {
                name: 'API Call Node',
                icon: 'fas fa-globe',
                color: '#ec4899',
                inputs: ['input'],
                outputs: ['success', 'error'],
                properties: {
                    url: { type: 'text', label: 'URL' },
                    method: { type: 'select', label: 'Method', options: ['GET', 'POST', 'PUT', 'DELETE'] },
                    headers: { type: 'object', label: 'Headers' },
                    body: { type: 'textarea', label: 'Request Body' }
                }
            },
            'delay': {
                name: 'Delay Node',
                icon: 'fas fa-clock',
                color: '#6b7280',
                inputs: ['input'],
                outputs: ['output'],
                properties: {
                    duration: { type: 'number', label: 'Duration (ms)', default: 1000 },
                    unit: { type: 'select', label: 'Unit', options: ['milliseconds', 'seconds', 'minutes'] }
                }
            },
            'loop': {
                name: 'Loop Node',
                icon: 'fas fa-redo',
                color: '#f97316',
                inputs: ['input', 'items'],
                outputs: ['item', 'complete'],
                properties: {
                    type: { type: 'select', label: 'Loop Type', options: ['for_each', 'while', 'for'] },
                    condition: { type: 'text', label: 'Condition (for while loops)' },
                    max_iterations: { type: 'number', label: 'Max Iterations', default: 100 }
                }
            },
            'mcp_tool': {
                name: 'MCP Tool Node',
                icon: 'fas fa-tools',
                color: '#14b8a6',
                inputs: ['input'],
                outputs: ['output'],
                properties: {
                    server_name: { type: 'text', label: 'MCP Server Name' },
                    tool_name: { type: 'text', label: 'Tool Name' },
                    parameters: { type: 'object', label: 'Parameters' }
                }
            }
        };
    }

    initializeCanvas() {
        // This would be called when the canvas element is available
        this.setupEventListeners();
    }

    setupEventListeners() {
        // Canvas event listeners would be set up here
        // For now, we'll define the methods that would handle these events
    }

    createNode(type, x, y, properties = {}) {
        const nodeType = this.nodeTypes[type];
        if (!nodeType) {
            throw new Error(`Unknown node type: ${type}`);
        }

        const node = {
            id: this.generateId(),
            type: type,
            name: properties.name || nodeType.name,
            x: x,
            y: y,
            width: 200,
            height: 100,
            properties: { ...properties },
            inputs: nodeType.inputs.map(input => ({
                name: input,
                connected: false,
                connectionId: null
            })),
            outputs: nodeType.outputs.map(output => ({
                name: output,
                connected: false,
                connections: []
            }))
        };

        this.nodes.set(node.id, node);
        return node;
    }

    createConnection(fromNodeId, fromOutput, toNodeId, toInput) {
        const fromNode = this.nodes.get(fromNodeId);
        const toNode = this.nodes.get(toNodeId);

        if (!fromNode || !toNode) {
            throw new Error('Invalid node IDs for connection');
        }

        const connection = {
            id: this.generateId(),
            from: {
                nodeId: fromNodeId,
                output: fromOutput
            },
            to: {
                nodeId: toNodeId,
                input: toInput
            }
        };

        // Update node connection states
        const fromOutputPort = fromNode.outputs.find(o => o.name === fromOutput);
        const toInputPort = toNode.inputs.find(i => i.name === toInput);

        if (fromOutputPort && toInputPort) {
            fromOutputPort.connections.push(connection.id);
            toInputPort.connected = true;
            toInputPort.connectionId = connection.id;
        }

        this.connections.set(connection.id, connection);
        return connection;
    }

    deleteNode(nodeId) {
        const node = this.nodes.get(nodeId);
        if (!node) return;

        // Remove all connections to/from this node
        const connectionsToRemove = [];
        for (const [connectionId, connection] of this.connections) {
            if (connection.from.nodeId === nodeId || connection.to.nodeId === nodeId) {
                connectionsToRemove.push(connectionId);
            }
        }

        connectionsToRemove.forEach(connectionId => {
            this.deleteConnection(connectionId);
        });

        this.nodes.delete(nodeId);
    }

    deleteConnection(connectionId) {
        const connection = this.connections.get(connectionId);
        if (!connection) return;

        // Update node connection states
        const fromNode = this.nodes.get(connection.from.nodeId);
        const toNode = this.nodes.get(connection.to.nodeId);

        if (fromNode) {
            const fromOutput = fromNode.outputs.find(o => o.name === connection.from.output);
            if (fromOutput) {
                fromOutput.connections = fromOutput.connections.filter(id => id !== connectionId);
            }
        }

        if (toNode) {
            const toInput = toNode.inputs.find(i => i.name === connection.to.input);
            if (toInput) {
                toInput.connected = false;
                toInput.connectionId = null;
            }
        }

        this.connections.delete(connectionId);
    }

    validateWorkflow() {
        const errors = [];
        const warnings = [];

        // Check for disconnected nodes
        for (const [nodeId, node] of this.nodes) {
            if (node.type !== 'input' && node.inputs.some(input => !input.connected)) {
                warnings.push(`Node "${node.name}" has disconnected inputs`);
            }
            
            if (node.type !== 'output' && node.outputs.every(output => output.connections.length === 0)) {
                warnings.push(`Node "${node.name}" has no output connections`);
            }
        }

        // Check for cycles
        if (this.hasCycles()) {
            errors.push('Workflow contains cycles');
        }

        // Check for required properties
        for (const [nodeId, node] of this.nodes) {
            const nodeType = this.nodeTypes[node.type];
            for (const [propName, propConfig] of Object.entries(nodeType.properties)) {
                if (propConfig.required && !node.properties[propName]) {
                    errors.push(`Node "${node.name}" missing required property: ${propName}`);
                }
            }
        }

        return { errors, warnings, valid: errors.length === 0 };
    }

    hasCycles() {
        const visited = new Set();
        const recursionStack = new Set();

        const hasCycleDFS = (nodeId) => {
            if (recursionStack.has(nodeId)) {
                return true;
            }
            if (visited.has(nodeId)) {
                return false;
            }

            visited.add(nodeId);
            recursionStack.add(nodeId);

            const node = this.nodes.get(nodeId);
            if (node) {
                for (const output of node.outputs) {
                    for (const connectionId of output.connections) {
                        const connection = this.connections.get(connectionId);
                        if (connection && hasCycleDFS(connection.to.nodeId)) {
                            return true;
                        }
                    }
                }
            }

            recursionStack.delete(nodeId);
            return false;
        };

        for (const nodeId of this.nodes.keys()) {
            if (!visited.has(nodeId)) {
                if (hasCycleDFS(nodeId)) {
                    return true;
                }
            }
        }

        return false;
    }

    async executeWorkflow(inputs = {}) {
        const validation = this.validateWorkflow();
        if (!validation.valid) {
            throw new Error(`Workflow validation failed: ${validation.errors.join(', ')}`);
        }

        const executionContext = {
            inputs: inputs,
            nodeResults: new Map(),
            executionOrder: this.getExecutionOrder()
        };

        const results = [];

        for (const nodeId of executionContext.executionOrder) {
            const node = this.nodes.get(nodeId);
            if (!node) continue;

            try {
                const nodeResult = await this.executeNode(node, executionContext);
                executionContext.nodeResults.set(nodeId, nodeResult);
                results.push({
                    nodeId: nodeId,
                    nodeName: node.name,
                    result: nodeResult,
                    success: true
                });
            } catch (error) {
                results.push({
                    nodeId: nodeId,
                    nodeName: node.name,
                    error: error.message,
                    success: false
                });
                
                // Stop execution on error (could be made configurable)
                break;
            }
        }

        return {
            success: results.every(r => r.success),
            results: results,
            executionTime: Date.now() - executionContext.startTime
        };
    }

    async executeNode(node, context) {
        const startTime = Date.now();

        // Get input values from connected nodes
        const inputValues = {};
        for (const input of node.inputs) {
            if (input.connected && input.connectionId) {
                const connection = this.connections.get(input.connectionId);
                if (connection) {
                    const sourceResult = context.nodeResults.get(connection.from.nodeId);
                    if (sourceResult) {
                        inputValues[input.name] = sourceResult[connection.from.output] || sourceResult;
                    }
                }
            }
        }

        let result;

        switch (node.type) {
            case 'input':
                result = context.inputs[node.properties.name] || node.properties.default_value;
                break;

            case 'prompt':
                if (node.properties.prompt_id) {
                    const promptResult = await this.promptLab.executePrompt(
                        node.properties.prompt_id,
                        { ...node.properties.variables, ...inputValues }
                    );
                    result = promptResult.result;
                } else {
                    throw new Error('No prompt selected');
                }
                break;

            case 'chain':
                if (node.properties.chain_id) {
                    const chainResult = await this.promptLab.executePromptChain(
                        node.properties.chain_id,
                        inputValues
                    );
                    result = chainResult.results;
                } else {
                    throw new Error('No chain selected');
                }
                break;

            case 'condition':
                const conditionResult = this.evaluateCondition(
                    node.properties.condition,
                    inputValues
                );
                result = {
                    true: conditionResult,
                    false: !conditionResult,
                    value: conditionResult
                };
                break;

            case 'transform':
                result = this.executeTransformation(
                    node.properties.transformation,
                    inputValues
                );
                break;

            case 'api':
                result = await this.executeApiCall(node.properties, inputValues);
                break;

            case 'delay':
                await this.delay(node.properties.duration || 1000);
                result = inputValues.input;
                break;

            case 'loop':
                result = await this.executeLoop(node, inputValues, context);
                break;

            case 'mcp_tool':
                result = await this.executeMCPTool(node.properties, inputValues);
                break;

            case 'output':
                result = {
                    [node.properties.name]: inputValues.input,
                    format: node.properties.format
                };
                break;

            default:
                throw new Error(`Unknown node type: ${node.type}`);
        }

        return {
            ...result,
            executionTime: Date.now() - startTime,
            nodeId: node.id
        };
    }

    getExecutionOrder() {
        const visited = new Set();
        const order = [];

        const visit = (nodeId) => {
            if (visited.has(nodeId)) return;
            visited.add(nodeId);

            const node = this.nodes.get(nodeId);
            if (!node) return;

            // Visit all input dependencies first
            for (const input of node.inputs) {
                if (input.connected && input.connectionId) {
                    const connection = this.connections.get(input.connectionId);
                    if (connection) {
                        visit(connection.from.nodeId);
                    }
                }
            }

            order.push(nodeId);
        };

        // Start with input nodes
        for (const [nodeId, node] of this.nodes) {
            if (node.type === 'input') {
                visit(nodeId);
            }
        }

        // Visit any remaining unvisited nodes
        for (const nodeId of this.nodes.keys()) {
            visit(nodeId);
        }

        return order;
    }

    evaluateCondition(condition, context) {
        try {
            // Simple condition evaluation
            // In production, use a safer evaluation method
            const code = condition.replace(/\$\{(\w+(?:\.\w+)*)\}/g, (match, path) => {
                const value = this.getNestedValue(context, path);
                return JSON.stringify(value);
            });
            return eval(code);
        } catch (error) {
            console.error('Condition evaluation error:', error);
            return false;
        }
    }

    executeTransformation(transformation, context) {
        try {
            // Create a safe execution context
            const func = new Function('input', 'context', transformation);
            return func(context.input, context);
        } catch (error) {
            throw new Error(`Transformation error: ${error.message}`);
        }
    }

    async executeApiCall(properties, context) {
        const { url, method, headers, body } = properties;
        
        try {
            const response = await fetch(url, {
                method: method || 'GET',
                headers: {
                    'Content-Type': 'application/json',
                    ...headers
                },
                body: method !== 'GET' ? JSON.stringify(body || context) : undefined
            });

            const result = await response.json();
            
            return {
                success: response.ok,
                status: response.status,
                data: result,
                error: response.ok ? null : result
            };
        } catch (error) {
            return {
                success: false,
                error: error.message
            };
        }
    }

    async executeLoop(node, inputValues, context) {
        const { type, condition, max_iterations } = node.properties;
        const results = [];
        let iterations = 0;

        if (type === 'for_each') {
            const items = inputValues.items || [];
            for (const item of items) {
                if (iterations >= (max_iterations || 100)) break;
                
                // Execute loop body (would need to identify connected nodes)
                results.push({
                    item: item,
                    iteration: iterations,
                    result: item // Simplified
                });
                iterations++;
            }
        } else if (type === 'while') {
            while (this.evaluateCondition(condition, { ...inputValues, iteration: iterations })) {
                if (iterations >= (max_iterations || 100)) break;
                
                results.push({
                    iteration: iterations,
                    result: inputValues.input
                });
                iterations++;
            }
        }

        return {
            complete: true,
            iterations: iterations,
            results: results
        };
    }

    async executeMCPTool(properties, inputValues) {
        // This would integrate with your MCP system
        // For now, return a mock result
        return {
            success: true,
            result: `MCP tool ${properties.tool_name} executed`,
            server: properties.server_name,
            parameters: properties.parameters
        };
    }

    delay(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    getNestedValue(obj, path) {
        return path.split('.').reduce((current, key) => {
            return current && current[key] !== undefined ? current[key] : undefined;
        }, obj);
    }

    // Workflow serialization
    exportWorkflow() {
        return {
            nodes: Array.from(this.nodes.entries()).map(([id, node]) => ({ id, ...node })),
            connections: Array.from(this.connections.entries()).map(([id, conn]) => ({ id, ...conn })),
            metadata: {
                name: this.workflowName || 'Untitled Workflow',
                description: this.workflowDescription || '',
                created: new Date().toISOString(),
                version: '1.0.0'
            }
        };
    }

    importWorkflow(workflowData) {
        this.nodes.clear();
        this.connections.clear();

        // Import nodes
        for (const nodeData of workflowData.nodes) {
            const { id, ...node } = nodeData;
            this.nodes.set(id, node);
        }

        // Import connections
        for (const connData of workflowData.connections) {
            const { id, ...connection } = connData;
            this.connections.set(id, connection);
        }

        this.workflowName = workflowData.metadata?.name;
        this.workflowDescription = workflowData.metadata?.description;
    }

    // Convert workflow to PromptLab workflow
    async convertToPromptLabWorkflow() {
        const validation = this.validateWorkflow();
        if (!validation.valid) {
            throw new Error(`Cannot convert invalid workflow: ${validation.errors.join(', ')}`);
        }

        // Create chains for connected prompt sequences
        const chains = [];
        const workflows = [];

        // Identify prompt sequences
        const promptSequences = this.identifyPromptSequences();
        
        for (const sequence of promptSequences) {
            const chain = this.promptLab.createPromptChain({
                name: `Chain from ${sequence[0].name}`,
                description: `Auto-generated chain from workflow`,
                prompts: sequence.map(node => node.properties.prompt_id).filter(Boolean),
                flow_type: 'sequential'
            });
            chains.push(chain);
        }

        // Create workflow
        const workflow = this.promptLab.createWorkflow({
            name: this.workflowName || 'Converted Workflow',
            description: this.workflowDescription || 'Converted from visual workflow',
            type: 'converted',
            chains: chains.map(c => c.id),
            input_schema: this.extractInputSchema(),
            output_schema: this.extractOutputSchema()
        });

        return workflow;
    }

    identifyPromptSequences() {
        // Identify sequences of connected prompt nodes
        const sequences = [];
        const visited = new Set();

        for (const [nodeId, node] of this.nodes) {
            if (node.type === 'prompt' && !visited.has(nodeId)) {
                const sequence = this.tracePromptSequence(nodeId, visited);
                if (sequence.length > 0) {
                    sequences.push(sequence);
                }
            }
        }

        return sequences;
    }

    tracePromptSequence(startNodeId, visited) {
        const sequence = [];
        let currentNodeId = startNodeId;

        while (currentNodeId && !visited.has(currentNodeId)) {
            const node = this.nodes.get(currentNodeId);
            if (!node || node.type !== 'prompt') break;

            visited.add(currentNodeId);
            sequence.push(node);

            // Find next prompt node
            currentNodeId = null;
            for (const output of node.outputs) {
                for (const connectionId of output.connections) {
                    const connection = this.connections.get(connectionId);
                    if (connection) {
                        const nextNode = this.nodes.get(connection.to.nodeId);
                        if (nextNode && nextNode.type === 'prompt') {
                            currentNodeId = connection.to.nodeId;
                            break;
                        }
                    }
                }
                if (currentNodeId) break;
            }
        }

        return sequence;
    }

    extractInputSchema() {
        const schema = {};
        for (const [nodeId, node] of this.nodes) {
            if (node.type === 'input') {
                schema[node.properties.name] = {
                    type: node.properties.type || 'string',
                    required: node.properties.required || false,
                    default: node.properties.default_value
                };
            }
        }
        return schema;
    }

    extractOutputSchema() {
        const schema = {};
        for (const [nodeId, node] of this.nodes) {
            if (node.type === 'output') {
                schema[node.properties.name] = {
                    type: 'string', // Could be inferred from connected nodes
                    format: node.properties.format || 'text'
                };
            }
        }
        return schema;
    }

    generateId() {
        return 'node_' + Math.random().toString(36).substr(2, 9) + Date.now().toString(36);
    }
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = WorkflowBuilder;
} else {
    window.WorkflowBuilder = WorkflowBuilder;
}