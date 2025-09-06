/**
 * MikeAI Agent Hub - Main Application Controller
 * Comprehensive AI Agent Management System
 */

class AgentHub {
    constructor() {
        this.promptLab = new PromptLab();
        this.workflowBuilder = new WorkflowBuilder(this.promptLab);
        this.agents = new Map();
        this.activeTab = 'dashboard';
        this.isInitialized = false;
        this.updateInterval = null;
        this.init();
    }

    async init() {
        try {
            await this.initializeComponents();
            this.setupEventListeners();
            this.startPeriodicUpdates();
            this.loadInitialData();
            this.isInitialized = true;
            console.log('🚀 MikeAI Agent Hub initialized successfully');
        } catch (error) {
            console.error('❌ Failed to initialize Agent Hub:', error);
        }
    }

    async initializeComponents() {
        // Initialize all subsystems
        await this.promptLab.init?.();
        await this.loadAgents();
        await this.loadWorkflows();
        await this.connectToBackend();
    }

    setupEventListeners() {
        // Navigation
        document.querySelectorAll('.nav-item').forEach(item => {
            item.addEventListener('click', (e) => {
                const tab = e.currentTarget.dataset.tab;
                if (tab) this.switchTab(tab);
            });
        });

        // Header actions
        document.getElementById('refresh-btn')?.addEventListener('click', () => {
            this.refreshData();
        });

        document.getElementById('create-agent-btn')?.addEventListener('click', () => {
            this.showCreateAgentModal();
        });

        // Modal controls
        document.getElementById('close-modal')?.addEventListener('click', () => {
            this.hideModal('create-agent-modal');
        });

        document.getElementById('cancel-create')?.addEventListener('click', () => {
            this.hideModal('create-agent-modal');
        });

        // Form submission
        document.getElementById('create-agent-form')?.addEventListener('submit', (e) => {
            e.preventDefault();
            this.handleCreateAgent();
        });

        // VS Code integration
        document.getElementById('launch-vscode')?.addEventListener('click', () => {
            this.launchVSCode();
        });

        document.getElementById('connect-agents')?.addEventListener('click', () => {
            this.connectAgentsToVSCode();
        });
    }

    switchTab(tabName) {
        // Update navigation
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.remove('active');
        });
        document.querySelector(`[data-tab="${tabName}"]`)?.classList.add('active');

        // Update content
        document.querySelectorAll('[id$="-content"]').forEach(content => {
            content.classList.add('hidden');
        });
        
        const targetContent = document.getElementById(`${tabName}-content`);
        if (targetContent) {
            targetContent.classList.remove('hidden');
        } else {
            // Show dashboard by default
            document.getElementById('dashboard-content')?.classList.remove('hidden');
        }

        // Update page title
        const titles = {
            dashboard: 'Agent Dashboard',
            analytics: 'Analytics & Insights',
            agents: 'Agent Management',
            workflows: 'Workflow Builder',
            benchmarks: 'Performance Benchmarks',
            research: 'Research Hub',
            knowledge: 'Knowledge Base',
            prompts: 'Prompt Laboratory',
            vscode: 'VS Code Integration',
            protocols: 'Communication Protocols',
            medical: 'Medical AI Assistant'
        };
        
        document.getElementById('page-title').textContent = titles[tabName] || 'MikeAI Hub';
        this.activeTab = tabName;

        // Load tab-specific content
        this.loadTabContent(tabName);
    }

    async loadTabContent(tabName) {
        switch (tabName) {
            case 'dashboard':
                await this.loadDashboard();
                break;
            case 'agents':
                await this.loadAgentsView();
                break;
            case 'workflows':
                await this.loadWorkflowBuilder();
                break;
            case 'prompts':
                await this.loadPromptLab();
                break;
            case 'research':
                await this.loadResearchHub();
                break;
            case 'knowledge':
                await this.loadKnowledgeBase();
                break;
            case 'vscode':
                await this.loadVSCodeIntegration();
                break;
            case 'protocols':
                await this.loadProtocolsView();
                break;
            case 'medical':
                await this.loadMedicalAssistant();
                break;
        }
    }
}  
  async loadDashboard() {
        try {
            const analytics = this.promptLab.getOverallAnalytics();
            const agents = Array.from(this.agents.values());
            
            // Update metrics
            document.getElementById('active-agents').textContent = 
                agents.filter(a => a.status === 'active').length;
            document.getElementById('tasks-completed').textContent = 
                analytics.total_executions.toLocaleString();
            document.getElementById('success-rate').textContent = 
                `${(analytics.avg_success_rate * 100).toFixed(1)}%`;
            document.getElementById('learning-progress').textContent = 
                `${Math.round(agents.reduce((sum, a) => sum + (a.learning_progress || 0), 0) / agents.length || 0)}%`;

            // Load agent grid
            await this.renderAgentGrid('agent-grid', agents.slice(0, 6));
            
            // Load activity feed
            await this.renderActivityFeed();
            
        } catch (error) {
            console.error('Error loading dashboard:', error);
        }
    }

    async renderAgentGrid(containerId, agents) {
        const container = document.getElementById(containerId);
        if (!container) return;

        container.innerHTML = agents.map(agent => `
            <div class="agent-card" data-agent-id="${agent.id}">
                <div class="agent-header">
                    <div class="agent-info">
                        <h3>${agent.name}</h3>
                        <div class="agent-type">${agent.type}</div>
                    </div>
                    <div class="agent-status status-${agent.status}">
                        ${agent.status}
                    </div>
                </div>
                
                <div class="agent-metrics">
                    <div class="agent-metric">
                        <div class="agent-metric-value">${agent.tasks_completed || 0}</div>
                        <div class="agent-metric-label">Tasks</div>
                    </div>
                    <div class="agent-metric">
                        <div class="agent-metric-value">${((agent.success_rate || 0) * 100).toFixed(0)}%</div>
                        <div class="agent-metric-label">Success</div>
                    </div>
                    <div class="agent-metric">
                        <div class="agent-metric-value">${agent.learning_progress || 0}%</div>
                        <div class="agent-metric-label">Learning</div>
                    </div>
                </div>

                <div class="agent-capabilities">
                    <div class="capability-tags">
                        ${(agent.capabilities || []).map(cap => 
                            `<span class="capability-tag">${cap}</span>`
                        ).join('')}
                    </div>
                </div>

                <div class="agent-actions">
                    <button class="btn btn-small btn-secondary" onclick="agentHub.viewAgent('${agent.id}')">
                        <i class="fas fa-eye"></i> View
                    </button>
                    <button class="btn btn-small btn-primary" onclick="agentHub.runBenchmark('${agent.id}')">
                        <i class="fas fa-play"></i> Benchmark
                    </button>
                </div>
            </div>
        `).join('');
    }

    async renderActivityFeed() {
        const activities = await this.getRecentActivities();
        const container = document.getElementById('activity-feed');
        if (!container) return;

        container.innerHTML = activities.map(activity => `
            <div class="activity-item">
                <div class="activity-icon" style="background: ${activity.color};">
                    <i class="${activity.icon}"></i>
                </div>
                <div class="activity-content">
                    <div class="activity-title">${activity.title}</div>
                    <div class="activity-description">${activity.description}</div>
                    <div class="activity-time">${this.formatTimeAgo(activity.timestamp)}</div>
                </div>
            </div>
        `).join('');
    }    
async getRecentActivities() {
        // Mock activity data - in real implementation, this would come from your backend
        return [
            {
                title: 'Agent "CodeGen Pro" completed task',
                description: 'Generated React component with 95% accuracy',
                timestamp: new Date(Date.now() - 5 * 60 * 1000),
                icon: 'fas fa-check-circle',
                color: 'linear-gradient(135deg, #10b981, #059669)'
            },
            {
                title: 'New workflow created',
                description: 'ReAct + RAG workflow for research tasks',
                timestamp: new Date(Date.now() - 15 * 60 * 1000),
                icon: 'fas fa-project-diagram',
                color: 'linear-gradient(135deg, #3b82f6, #1d4ed8)'
            },
            {
                title: 'Benchmark completed',
                description: 'Agent "Research Assistant" improved by 12%',
                timestamp: new Date(Date.now() - 30 * 60 * 1000),
                icon: 'fas fa-trophy',
                color: 'linear-gradient(135deg, #f59e0b, #d97706)'
            },
            {
                title: 'MCP server deployed',
                description: 'Workflow converted to MCP server successfully',
                timestamp: new Date(Date.now() - 45 * 60 * 1000),
                icon: 'fas fa-server',
                color: 'linear-gradient(135deg, #8b5cf6, #7c3aed)'
            }
        ];
    }

    showCreateAgentModal() {
        // Populate prompt and model options
        this.populateCreateAgentForm();
        this.showModal('create-agent-modal');
    }

    populateCreateAgentForm() {
        // Populate available prompts
        const prompts = Array.from(this.promptLab.prompts.values());
        const primaryModelSelect = document.getElementById('primary-model');
        
        // Add available models (this would come from your backend)
        const models = [
            'qwen-coder-3', 'deepseek-coder', 'claude-3.5-sonnet', 
            'gpt-4', 'gemini-pro', 'llama-3.1'
        ];
        
        if (primaryModelSelect) {
            primaryModelSelect.innerHTML = '<option value="">Select primary model</option>' +
                models.map(model => `<option value="${model}">${model}</option>`).join('');
        }
    }

    async handleCreateAgent() {
        const form = document.getElementById('create-agent-form');
        const formData = new FormData(form);
        
        const capabilities = Array.from(form.querySelectorAll('input[name="capabilities"]:checked'))
            .map(cb => cb.value);

        const agentConfig = {
            name: formData.get('agent-name'),
            type: formData.get('agent-type'),
            primary_model: formData.get('primary-model'),
            capabilities: capabilities,
            system_prompt: formData.get('system-prompt'),
            status: 'idle',
            created: new Date().toISOString(),
            tasks_completed: 0,
            success_rate: 0,
            learning_progress: 0
        };

        try {
            const agent = await this.createAgent(agentConfig);
            this.hideModal('create-agent-modal');
            this.showMessage('Agent created successfully!', 'success');
            await this.refreshData();
        } catch (error) {
            this.showMessage(`Failed to create agent: ${error.message}`, 'error');
        }
    }

    async createAgent(config) {
        const agent = {
            id: this.generateId(),
            ...config,
            workflows: [],
            prompts: [],
            performance_history: [],
            learning_metrics: {
                improvement_rate: 0,
                knowledge_retention: 0,
                adaptation_speed: 0
            }
        };

        this.agents.set(agent.id, agent);
        return agent;
    }

    async viewAgent(agentId) {
        const agent = this.agents.get(agentId);
        if (!agent) return;

        // Switch to agents tab and highlight the agent
        this.switchTab('agents');
        // Implementation for detailed agent view would go here
    }

    async runBenchmark(agentId) {
        const agent = this.agents.get(agentId);
        if (!agent) return;

        agent.status = 'benchmarking';
        this.showMessage(`Running benchmark for ${agent.name}...`, 'info');

        try {
            // Simulate benchmark execution
            await this.delay(3000);
            
            // Update agent metrics
            agent.learning_progress = Math.min(100, (agent.learning_progress || 0) + Math.random() * 15);
            agent.success_rate = Math.min(1, (agent.success_rate || 0.5) + Math.random() * 0.1);
            agent.tasks_completed = (agent.tasks_completed || 0) + Math.floor(Math.random() * 10);
            agent.status = 'active';

            this.showMessage(`Benchmark completed! ${agent.name} improved by ${Math.floor(Math.random() * 20)}%`, 'success');
            await this.refreshData();
        } catch (error) {
            agent.status = 'idle';
            this.showMessage(`Benchmark failed: ${error.message}`, 'error');
        }
    }    a
sync loadPromptLab() {
        const contentArea = document.getElementById('content-area');
        if (!contentArea) return;

        contentArea.innerHTML = `
            <div class="prompt-lab-container">
                <div class="prompt-lab-header">
                    <div class="prompt-lab-nav">
                        <button class="btn btn-secondary prompt-tab active" data-tab="templates">
                            <i class="fas fa-layer-group"></i> Templates
                        </button>
                        <button class="btn btn-secondary prompt-tab" data-tab="prompts">
                            <i class="fas fa-comment-dots"></i> My Prompts
                        </button>
                        <button class="btn btn-secondary prompt-tab" data-tab="chains">
                            <i class="fas fa-link"></i> Chains
                        </button>
                        <button class="btn btn-secondary prompt-tab" data-tab="testing">
                            <i class="fas fa-flask"></i> Testing
                        </button>
                    </div>
                    <div class="prompt-lab-actions">
                        <button class="btn btn-primary" id="create-prompt-btn">
                            <i class="fas fa-plus"></i> Create Prompt
                        </button>
                        <button class="btn btn-primary" id="create-chain-btn">
                            <i class="fas fa-link"></i> Create Chain
                        </button>
                    </div>
                </div>

                <div class="prompt-lab-content">
                    <div id="templates-content" class="prompt-tab-content active">
                        <div class="template-grid" id="template-grid">
                            ${this.renderPromptTemplates()}
                        </div>
                    </div>

                    <div id="prompts-content" class="prompt-tab-content">
                        <div class="prompts-list" id="prompts-list">
                            ${this.renderUserPrompts()}
                        </div>
                    </div>

                    <div id="chains-content" class="prompt-tab-content">
                        <div class="chains-list" id="chains-list">
                            ${this.renderPromptChains()}
                        </div>
                    </div>

                    <div id="testing-content" class="prompt-tab-content">
                        <div class="prompt-tester" id="prompt-tester">
                            ${this.renderPromptTester()}
                        </div>
                    </div>
                </div>
            </div>
        `;

        this.setupPromptLabEventListeners();
    }

    renderPromptTemplates() {
        const templates = Array.from(this.promptLab.templates.values());
        return templates.map(template => `
            <div class="template-card" data-template-id="${template.name}">
                <div class="template-header">
                    <h3>${template.name}</h3>
                    <span class="template-type">${template.type}</span>
                </div>
                <p class="template-description">${template.description}</p>
                <div class="template-variables">
                    <strong>Variables:</strong> ${template.variables.join(', ')}
                </div>
                <div class="template-actions">
                    <button class="btn btn-small btn-secondary" onclick="agentHub.previewTemplate('${template.name}')">
                        <i class="fas fa-eye"></i> Preview
                    </button>
                    <button class="btn btn-small btn-primary" onclick="agentHub.useTemplate('${template.name}')">
                        <i class="fas fa-plus"></i> Use Template
                    </button>
                </div>
            </div>
        `).join('');
    }

    renderUserPrompts() {
        const prompts = Array.from(this.promptLab.prompts.values());
        return `
            <div class="prompts-header">
                <h3>Your Prompts (${prompts.length})</h3>
                <div class="prompts-filters">
                    <select id="prompt-type-filter">
                        <option value="">All Types</option>
                        <option value="react">ReAct</option>
                        <option value="rag">RAG</option>
                        <option value="cot">Chain of Thought</option>
                        <option value="custom">Custom</option>
                    </select>
                    <input type="text" id="prompt-search" placeholder="Search prompts...">
                </div>
            </div>
            <div class="prompts-grid">
                ${prompts.map(prompt => `
                    <div class="prompt-card" data-prompt-id="${prompt.id}">
                        <div class="prompt-header">
                            <h4>${prompt.name}</h4>
                            <span class="prompt-type">${prompt.type}</span>
                        </div>
                        <p class="prompt-description">${prompt.description}</p>
                        <div class="prompt-stats">
                            <span>Used: ${prompt.usage_count} times</span>
                            <span>Success: ${(prompt.success_rate * 100).toFixed(1)}%</span>
                        </div>
                        <div class="prompt-actions">
                            <button class="btn btn-small btn-secondary" onclick="agentHub.editPrompt('${prompt.id}')">
                                <i class="fas fa-edit"></i> Edit
                            </button>
                            <button class="btn btn-small btn-primary" onclick="agentHub.testPrompt('${prompt.id}')">
                                <i class="fas fa-play"></i> Test
                            </button>
                        </div>
                    </div>
                `).join('')}
            </div>
        `;
    }

    renderPromptChains() {
        const chains = Array.from(this.promptLab.chains.values());
        return `
            <div class="chains-header">
                <h3>Prompt Chains (${chains.length})</h3>
            </div>
            <div class="chains-grid">
                ${chains.map(chain => `
                    <div class="chain-card" data-chain-id="${chain.id}">
                        <div class="chain-header">
                            <h4>${chain.name}</h4>
                            <span class="chain-type">${chain.flow_type}</span>
                        </div>
                        <p class="chain-description">${chain.description}</p>
                        <div class="chain-prompts">
                            <strong>Prompts:</strong> ${chain.prompts.length} linked
                        </div>
                        <div class="chain-actions">
                            <button class="btn btn-small btn-secondary" onclick="agentHub.editChain('${chain.id}')">
                                <i class="fas fa-edit"></i> Edit
                            </button>
                            <button class="btn btn-small btn-primary" onclick="agentHub.executeChain('${chain.id}')">
                                <i class="fas fa-play"></i> Execute
                            </button>
                        </div>
                    </div>
                `).join('')}
            </div>
        `;
    }    r
enderPromptTester() {
        return `
            <div class="prompt-tester-container">
                <div class="tester-header">
                    <h3>Prompt Testing Environment</h3>
                    <div class="tester-controls">
                        <select id="test-prompt-select">
                            <option value="">Select a prompt to test</option>
                            ${Array.from(this.promptLab.prompts.values()).map(p => 
                                `<option value="${p.id}">${p.name}</option>`
                            ).join('')}
                        </select>
                        <button class="btn btn-primary" id="run-test-btn">
                            <i class="fas fa-play"></i> Run Test
                        </button>
                    </div>
                </div>

                <div class="tester-content">
                    <div class="tester-input">
                        <h4>Variables</h4>
                        <div id="test-variables" class="variables-container">
                            <p>Select a prompt to see its variables</p>
                        </div>
                    </div>

                    <div class="tester-output">
                        <h4>Results</h4>
                        <div id="test-results" class="results-container">
                            <p>Run a test to see results</p>
                        </div>
                    </div>
                </div>
            </div>
        `;
    }

    setupPromptLabEventListeners() {
        // Tab switching
        document.querySelectorAll('.prompt-tab').forEach(tab => {
            tab.addEventListener('click', (e) => {
                const tabName = e.currentTarget.dataset.tab;
                this.switchPromptTab(tabName);
            });
        });

        // Create buttons
        document.getElementById('create-prompt-btn')?.addEventListener('click', () => {
            this.showCreatePromptModal();
        });

        document.getElementById('create-chain-btn')?.addEventListener('click', () => {
            this.showCreateChainModal();
        });

        // Test prompt selection
        document.getElementById('test-prompt-select')?.addEventListener('change', (e) => {
            this.updateTestVariables(e.target.value);
        });

        document.getElementById('run-test-btn')?.addEventListener('click', () => {
            this.runPromptTest();
        });
    }

    switchPromptTab(tabName) {
        document.querySelectorAll('.prompt-tab').forEach(tab => {
            tab.classList.remove('active');
        });
        document.querySelector(`[data-tab="${tabName}"]`)?.classList.add('active');

        document.querySelectorAll('.prompt-tab-content').forEach(content => {
            content.classList.remove('active');
        });
        document.getElementById(`${tabName}-content`)?.classList.add('active');
    }

    async loadWorkflowBuilder() {
        const contentArea = document.getElementById('content-area');
        if (!contentArea) return;

        contentArea.innerHTML = `
            <div class="workflow-builder-container">
                <div class="workflow-toolbar">
                    <div class="toolbar-section">
                        <h3>Workflow Builder</h3>
                        <div class="workflow-info">
                            <input type="text" id="workflow-name" placeholder="Workflow Name" class="form-input">
                            <textarea id="workflow-description" placeholder="Description" class="form-textarea"></textarea>
                        </div>
                    </div>
                    
                    <div class="toolbar-section">
                        <div class="node-palette">
                            <h4>Node Types</h4>
                            <div class="palette-grid">
                                ${Object.entries(this.workflowBuilder.nodeTypes).map(([type, config]) => `
                                    <div class="palette-node" data-node-type="${type}" draggable="true">
                                        <i class="${config.icon}"></i>
                                        <span>${config.name}</span>
                                    </div>
                                `).join('')}
                            </div>
                        </div>
                    </div>

                    <div class="toolbar-section">
                        <div class="workflow-actions">
                            <button class="btn btn-secondary" id="validate-workflow">
                                <i class="fas fa-check"></i> Validate
                            </button>
                            <button class="btn btn-secondary" id="save-workflow">
                                <i class="fas fa-save"></i> Save
                            </button>
                            <button class="btn btn-primary" id="execute-workflow">
                                <i class="fas fa-play"></i> Execute
                            </button>
                            <button class="btn btn-primary" id="convert-to-mcp">
                                <i class="fas fa-server"></i> Convert to MCP
                            </button>
                        </div>
                    </div>
                </div>

                <div class="workflow-canvas-container">
                    <canvas id="workflow-canvas" width="1200" height="800"></canvas>
                </div>

                <div class="workflow-properties">
                    <h4>Properties</h4>
                    <div id="node-properties">
                        <p>Select a node to edit its properties</p>
                    </div>
                </div>
            </div>
        `;

        this.setupWorkflowBuilderEventListeners();
        this.initializeWorkflowCanvas();
    }

    setupWorkflowBuilderEventListeners() {
        // Workflow actions
        document.getElementById('validate-workflow')?.addEventListener('click', () => {
            this.validateCurrentWorkflow();
        });

        document.getElementById('save-workflow')?.addEventListener('click', () => {
            this.saveCurrentWorkflow();
        });

        document.getElementById('execute-workflow')?.addEventListener('click', () => {
            this.executeCurrentWorkflow();
        });

        document.getElementById('convert-to-mcp')?.addEventListener('click', () => {
            this.convertWorkflowToMCP();
        });

        // Node palette drag and drop
        document.querySelectorAll('.palette-node').forEach(node => {
            node.addEventListener('dragstart', (e) => {
                e.dataTransfer.setData('text/plain', e.currentTarget.dataset.nodeType);
            });
        });
    }

    initializeWorkflowCanvas() {
        const canvas = document.getElementById('workflow-canvas');
        if (!canvas) return;

        // Set up canvas for workflow building
        this.workflowBuilder.canvas = canvas;
        
        canvas.addEventListener('drop', (e) => {
            e.preventDefault();
            const nodeType = e.dataTransfer.getData('text/plain');
            const rect = canvas.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            
            this.workflowBuilder.createNode(nodeType, x, y);
            this.redrawCanvas();
        });

        canvas.addEventListener('dragover', (e) => {
            e.preventDefault();
        });
    }    // 
Utility methods
    showModal(modalId) {
        const modal = document.getElementById(modalId);
        if (modal) {
            modal.classList.add('active');
        }
    }

    hideModal(modalId) {
        const modal = document.getElementById(modalId);
        if (modal) {
            modal.classList.remove('active');
        }
    }

    showMessage(message, type = 'info') {
        // Create and show a temporary message
        const messageEl = document.createElement('div');
        messageEl.className = `message message-${type}`;
        messageEl.textContent = message;
        
        document.body.appendChild(messageEl);
        
        setTimeout(() => {
            messageEl.remove();
        }, 5000);
    }

    formatTimeAgo(date) {
        const now = new Date();
        const diff = now - date;
        const minutes = Math.floor(diff / 60000);
        const hours = Math.floor(diff / 3600000);
        const days = Math.floor(diff / 86400000);

        if (minutes < 1) return 'Just now';
        if (minutes < 60) return `${minutes}m ago`;
        if (hours < 24) return `${hours}h ago`;
        return `${days}d ago`;
    }

    delay(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    generateId() {
        return 'hub_' + Math.random().toString(36).substr(2, 9) + Date.now().toString(36);
    }

    async refreshData() {
        try {
            await this.loadInitialData();
            if (this.activeTab === 'dashboard') {
                await this.loadDashboard();
            }
            this.showMessage('Data refreshed successfully', 'success');
        } catch (error) {
            this.showMessage('Failed to refresh data', 'error');
        }
    }

    async loadInitialData() {
        // Load sample data for demonstration
        await this.loadSampleAgents();
        await this.loadSamplePrompts();
        await this.loadSampleWorkflows();
    }

    async loadSampleAgents() {
        const sampleAgents = [
            {
                name: 'CodeGen Pro',
                type: 'code-generation',
                primary_model: 'qwen-coder-3',
                capabilities: ['code-generation', 'debugging', 'refactoring'],
                status: 'active',
                tasks_completed: 247,
                success_rate: 0.94,
                learning_progress: 87
            },
            {
                name: 'Research Assistant',
                type: 'research',
                primary_model: 'claude-3.5-sonnet',
                capabilities: ['research', 'analysis', 'documentation'],
                status: 'learning',
                tasks_completed: 156,
                success_rate: 0.91,
                learning_progress: 73
            },
            {
                name: 'Test Automation',
                type: 'testing',
                primary_model: 'gpt-4',
                capabilities: ['testing', 'debugging', 'analysis'],
                status: 'idle',
                tasks_completed: 89,
                success_rate: 0.88,
                learning_progress: 65
            }
        ];

        for (const agentData of sampleAgents) {
            await this.createAgent(agentData);
        }
    }

    async loadSamplePrompts() {
        // Sample prompts are already loaded via templates
        // Create a few custom prompts
        const customPrompts = [
            {
                name: 'API Documentation Generator',
                description: 'Generate comprehensive API documentation',
                template: 'Generate detailed API documentation for the following code:\n\n{{code}}\n\nInclude:\n- Endpoint descriptions\n- Parameters\n- Response formats\n- Examples',
                variables: ['code'],
                type: 'documentation',
                category: 'development'
            },
            {
                name: 'Bug Report Analyzer',
                description: 'Analyze bug reports and suggest solutions',
                template: 'Analyze this bug report and provide a solution:\n\n{{bug_report}}\n\nProvide:\n1. Root cause analysis\n2. Suggested fix\n3. Prevention strategies',
                variables: ['bug_report'],
                type: 'analysis',
                category: 'debugging'
            }
        ];

        for (const promptData of customPrompts) {
            this.promptLab.createPrompt(promptData);
        }
    }

    async loadSampleWorkflows() {
        // Create sample workflows
        const workflows = [
            {
                name: 'Code Review Workflow',
                description: 'Automated code review with suggestions',
                type: 'automation',
                chains: [],
                input_schema: {
                    code: { type: 'string', required: true },
                    language: { type: 'string', required: true }
                },
                output_schema: {
                    review: { type: 'string' },
                    suggestions: { type: 'array' }
                }
            }
        ];

        for (const workflowData of workflows) {
            this.promptLab.createWorkflow(workflowData);
        }
    }

    startPeriodicUpdates() {
        this.updateInterval = setInterval(() => {
            if (this.activeTab === 'dashboard') {
                this.loadDashboard();
            }
        }, 30000); // Update every 30 seconds
    }

    async connectToBackend() {
        // Connect to your existing AI IDE backend
        try {
            // This would connect to your backend at ai-ide/backend/main.py
            console.log('🔗 Connecting to AI IDE backend...');
            // Implementation would go here
        } catch (error) {
            console.warn('⚠️ Backend connection failed, running in demo mode');
        }
    }

    async loadAgents() {
        // Load agents from backend or storage
    }

    async loadWorkflows() {
        // Load workflows from backend or storage
    }
}

// Initialize the Agent Hub when the page loads
document.addEventListener('DOMContentLoaded', () => {
    window.agentHub = new AgentHub();
});

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = AgentHub;
}