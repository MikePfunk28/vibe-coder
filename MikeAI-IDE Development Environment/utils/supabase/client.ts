import { createClient } from '@supabase/supabase-js';
import { supabaseUrl, publicAnonKey } from './info';

// Create Supabase client
export const supabase = createClient(supabaseUrl, publicAnonKey, {
  auth: {
    persistSession: true,
    autoRefreshToken: true,
  },
  realtime: {
    params: {
      eventsPerSecond: 10,
    },
  },
});

// Database schema types
export interface Database {
  public: {
    Tables: {
      agents: {
        Row: {
          id: string;
          name: string;
          type: string;
          status: string;
          capabilities: string[];
          specializations: string[];
          protocols: string[];
          learning_metrics: any;
          current_task: string | null;
          assigned_model: string | null;
          last_activity: string | null;
          resource_usage: any | null;
          created_at: string;
          updated_at: string;
        };
        Insert: {
          id?: string;
          name: string;
          type: string;
          status?: string;
          capabilities?: string[];
          specializations?: string[];
          protocols?: string[];
          learning_metrics?: any;
          current_task?: string | null;
          assigned_model?: string | null;
          last_activity?: string | null;
          resource_usage?: any | null;
        };
        Update: {
          id?: string;
          name?: string;
          type?: string;
          status?: string;
          capabilities?: string[];
          specializations?: string[];
          protocols?: string[];
          learning_metrics?: any;
          current_task?: string | null;
          assigned_model?: string | null;
          last_activity?: string | null;
          resource_usage?: any | null;
          updated_at?: string;
        };
      };
      workflows: {
        Row: {
          id: string;
          name: string;
          description: string;
          framework: string;
          steps: any[];
          status: string;
          assigned_agents: string[];
          success_rate: number;
          created_at: string;
          updated_at: string;
          last_run: string | null;
        };
        Insert: {
          id?: string;
          name: string;
          description: string;
          framework: string;
          steps?: any[];
          status?: string;
          assigned_agents?: string[];
          success_rate?: number;
          last_run?: string | null;
        };
        Update: {
          id?: string;
          name?: string;
          description?: string;
          framework?: string;
          steps?: any[];
          status?: string;
          assigned_agents?: string[];
          success_rate?: number;
          updated_at?: string;
          last_run?: string | null;
        };
      };
      research_items: {
        Row: {
          id: string;
          title: string;
          source: string;
          content: string;
          tags: string[];
          extracted_workflows: string[];
          relevance_score: number;
          created_at: string;
          last_analyzed: string | null;
        };
        Insert: {
          id?: string;
          title: string;
          source: string;
          content: string;
          tags?: string[];
          extracted_workflows?: string[];
          relevance_score?: number;
          last_analyzed?: string | null;
        };
        Update: {
          id?: string;
          title?: string;
          source?: string;
          content?: string;
          tags?: string[];
          extracted_workflows?: string[];
          relevance_score?: number;
          last_analyzed?: string | null;
        };
      };
      prompt_templates: {
        Row: {
          id: string;
          name: string;
          category: string;
          template: string;
          parameters: any[];
          examples: any[];
          performance: any;
          is_async: boolean;
          created_at: string;
          last_used: string | null;
        };
        Insert: {
          id?: string;
          name: string;
          category: string;
          template: string;
          parameters?: any[];
          examples?: any[];
          performance?: any;
          is_async?: boolean;
          last_used?: string | null;
        };
        Update: {
          id?: string;
          name?: string;
          category?: string;
          template?: string;
          parameters?: any[];
          examples?: any[];
          performance?: any;
          is_async?: boolean;
          last_used?: string | null;
        };
      };
      knowledge_items: {
        Row: {
          id: string;
          title: string;
          content: string;
          category: string;
          tags: string[];
          embedding: number[] | null;
          relevance_score: number;
          source: string | null;
          created_at: string;
          last_accessed: string;
        };
        Insert: {
          id?: string;
          title: string;
          content: string;
          category: string;
          tags?: string[];
          embedding?: number[] | null;
          relevance_score?: number;
          source?: string | null;
          last_accessed?: string;
        };
        Update: {
          id?: string;
          title?: string;
          content?: string;
          category?: string;
          tags?: string[];
          embedding?: number[] | null;
          relevance_score?: number;
          source?: string | null;
          last_accessed?: string;
        };
      };
      medical_consultations: {
        Row: {
          id: string;
          patient_id: string | null;
          symptoms: string[];
          diagnosis: string[];
          recommendations: string[];
          confidence: number;
          follow_up: string | null;
          agent_id: string;
          created_at: string;
        };
        Insert: {
          id?: string;
          patient_id?: string | null;
          symptoms: string[];
          diagnosis: string[];
          recommendations: string[];
          confidence: number;
          follow_up?: string | null;
          agent_id: string;
        };
        Update: {
          id?: string;
          patient_id?: string | null;
          symptoms?: string[];
          diagnosis?: string[];
          recommendations?: string[];
          confidence?: number;
          follow_up?: string | null;
          agent_id?: string;
        };
      };
      memory_contexts: {
        Row: {
          id: string;
          file_path: string | null;
          scopes: any;
          embedding: number[] | null;
          created_at: string;
          updated_at: string;
        };
        Insert: {
          id?: string;
          file_path?: string | null;
          scopes: any;
          embedding?: number[] | null;
        };
        Update: {
          id?: string;
          file_path?: string | null;
          scopes?: any;
          embedding?: number[] | null;
          updated_at?: string;
        };
      };
      ai_models: {
        Row: {
          id: string;
          name: string;
          type: string;
          provider: string;
          status: string;
          capabilities: string[];
          resource_usage: any | null;
          created_at: string;
          updated_at: string;
        };
        Insert: {
          id?: string;
          name: string;
          type: string;
          provider: string;
          status?: string;
          capabilities?: string[];
          resource_usage?: any | null;
        };
        Update: {
          id?: string;
          name?: string;
          type?: string;
          provider?: string;
          status?: string;
          capabilities?: string[];
          resource_usage?: any | null;
          updated_at?: string;
        };
      };
    };
  };
}

// Helper functions for database operations
export const dbHelpers = {
  // Agent operations
  async getAgents() {
    const { data, error } = await supabase
      .from('agents')
      .select('*')
      .order('created_at', { ascending: false });
    
    if (error) throw error;
    return data || [];
  },

  async createAgent(agent: Database['public']['Tables']['agents']['Insert']) {
    const { data, error } = await supabase
      .from('agents')
      .insert(agent)
      .select()
      .single();
    
    if (error) throw error;
    return data;
  },

  async updateAgent(id: string, updates: Database['public']['Tables']['agents']['Update']) {
    const { data, error } = await supabase
      .from('agents')
      .update({ ...updates, updated_at: new Date().toISOString() })
      .eq('id', id)
      .select()
      .single();
    
    if (error) throw error;
    return data;
  },

  // Workflow operations
  async getWorkflows() {
    const { data, error } = await supabase
      .from('workflows')
      .select('*')
      .order('created_at', { ascending: false });
    
    if (error) throw error;
    return data || [];
  },

  async createWorkflow(workflow: Database['public']['Tables']['workflows']['Insert']) {
    const { data, error } = await supabase
      .from('workflows')
      .insert(workflow)
      .select()
      .single();
    
    if (error) throw error;
    return data;
  },

  // Research operations
  async getResearchItems() {
    const { data, error } = await supabase
      .from('research_items')
      .select('*')
      .order('created_at', { ascending: false });
    
    if (error) throw error;
    return data || [];
  },

  async createResearchItem(research: Database['public']['Tables']['research_items']['Insert']) {
    const { data, error } = await supabase
      .from('research_items')
      .insert(research)
      .select()
      .single();
    
    if (error) throw error;
    return data;
  },

  // Knowledge operations
  async getKnowledgeItems() {
    const { data, error } = await supabase
      .from('knowledge_items')
      .select('*')
      .order('created_at', { ascending: false });
    
    if (error) throw error;
    return data || [];
  },

  async searchKnowledge(query: string, category?: string) {
    let queryBuilder = supabase
      .from('knowledge_items')
      .select('*')
      .textSearch('content', query);
    
    if (category) {
      queryBuilder = queryBuilder.eq('category', category);
    }
    
    const { data, error } = await queryBuilder
      .order('relevance_score', { ascending: false })
      .limit(20);
    
    if (error) throw error;
    return data || [];
  },

  // Real-time subscriptions
  subscribeToAgents(callback: (payload: any) => void) {
    return supabase
      .channel('agents-changes')
      .on('postgres_changes', 
        { event: '*', schema: 'public', table: 'agents' }, 
        callback
      )
      .subscribe();
  },

  subscribeToWorkflows(callback: (payload: any) => void) {
    return supabase
      .channel('workflows-changes')
      .on('postgres_changes', 
        { event: '*', schema: 'public', table: 'workflows' }, 
        callback
      )
      .subscribe();
  }
};