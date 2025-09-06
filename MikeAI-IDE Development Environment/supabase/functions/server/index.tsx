import { Hono } from "npm:hono";
import { cors } from "npm:hono/cors";
import { logger } from "npm:hono/logger";
import * as kv from "./kv_store.tsx";

const app = new Hono();

// Enable logger
app.use('*', logger(console.log));

// Enable CORS for all routes and methods
app.use(
  "/*",
  cors({
    origin: "*",
    allowHeaders: ["Content-Type", "Authorization"],
    allowMethods: ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    exposeHeaders: ["Content-Length"],
    maxAge: 600,
  }),
);

// Health check endpoint
app.get("/make-server-0c4ad0e5/health", (c) => {
  return c.json({ status: "ok" });
});

// AI Models Management
app.get("/make-server-0c4ad0e5/models", async (c) => {
  try {
    const models = await kv.get("ai_models") || [];
    return c.json({ models });
  } catch (error) {
    console.log("Error fetching models:", error);
    return c.json({ error: "Failed to fetch models" }, 500);
  }
});

app.post("/make-server-0c4ad0e5/models", async (c) => {
  try {
    const { model } = await c.req.json();
    const models = await kv.get("ai_models") || [];
    const updatedModels = [...models, { ...model, id: crypto.randomUUID(), createdAt: new Date().toISOString() }];
    await kv.set("ai_models", updatedModels);
    return c.json({ success: true, models: updatedModels });
  } catch (error) {
    console.log("Error adding model:", error);
    return c.json({ error: "Failed to add model" }, 500);
  }
});

app.put("/make-server-0c4ad0e5/models/:id/status", async (c) => {
  try {
    const id = c.req.param("id");
    const { status } = await c.req.json();
    const models = await kv.get("ai_models") || [];
    const updatedModels = models.map(model => 
      model.id === id ? { ...model, status, lastUpdated: new Date().toISOString() } : model
    );
    await kv.set("ai_models", updatedModels);
    return c.json({ success: true, models: updatedModels });
  } catch (error) {
    console.log("Error updating model status:", error);
    return c.json({ error: "Failed to update model status" }, 500);
  }
});

// Memory System
app.get("/make-server-0c4ad0e5/memory/contexts", async (c) => {
  try {
    const contexts = await kv.getByPrefix("context_");
    return c.json({ contexts });
  } catch (error) {
    console.log("Error fetching contexts:", error);
    return c.json({ error: "Failed to fetch contexts" }, 500);
  }
});

app.post("/make-server-0c4ad0e5/memory/contexts", async (c) => {
  try {
    const context = await c.req.json();
    const contextId = `context_${crypto.randomUUID()}`;
    await kv.set(contextId, { ...context, id: contextId, createdAt: new Date().toISOString() });
    return c.json({ success: true, contextId });
  } catch (error) {
    console.log("Error saving context:", error);
    return c.json({ error: "Failed to save context" }, 500);
  }
});

app.get("/make-server-0c4ad0e5/memory/file-contexts/:filePath", async (c) => {
  try {
    const filePath = c.req.param("filePath");
    const contextKey = `file_context_${btoa(filePath)}`;
    const context = await kv.get(contextKey);
    return c.json({ context });
  } catch (error) {
    console.log("Error fetching file context:", error);
    return c.json({ error: "Failed to fetch file context" }, 500);
  }
});

app.post("/make-server-0c4ad0e5/memory/file-contexts", async (c) => {
  try {
    const { filePath, scopes, embedding } = await c.req.json();
    const contextKey = `file_context_${btoa(filePath)}`;
    const context = {
      filePath,
      scopes,
      embedding,
      lastUpdated: new Date().toISOString()
    };
    await kv.set(contextKey, context);
    return c.json({ success: true });
  } catch (error) {
    console.log("Error saving file context:", error);
    return c.json({ error: "Failed to save file context" }, 500);
  }
});

// Agents Management
app.get("/make-server-0c4ad0e5/agents", async (c) => {
  try {
    const agents = await kv.get("agents") || [];
    return c.json({ agents });
  } catch (error) {
    console.log("Error fetching agents:", error);
    return c.json({ error: "Failed to fetch agents" }, 500);
  }
});

app.post("/make-server-0c4ad0e5/agents", async (c) => {
  try {
    const agent = await c.req.json();
    const agents = await kv.get("agents") || [];
    const newAgent = { 
      ...agent, 
      id: crypto.randomUUID(), 
      status: "standby",
      createdAt: new Date().toISOString() 
    };
    const updatedAgents = [...agents, newAgent];
    await kv.set("agents", updatedAgents);
    return c.json({ success: true, agent: newAgent, agents: updatedAgents });
  } catch (error) {
    console.log("Error creating agent:", error);
    return c.json({ error: "Failed to create agent" }, 500);
  }
});

app.put("/make-server-0c4ad0e5/agents/:id/status", async (c) => {
  try {
    const id = c.req.param("id");
    const { status } = await c.req.json();
    const agents = await kv.get("agents") || [];
    const updatedAgents = agents.map(agent => 
      agent.id === id ? { ...agent, status, lastActivity: new Date().toISOString() } : agent
    );
    await kv.set("agents", updatedAgents);
    return c.json({ success: true, agents: updatedAgents });
  } catch (error) {
    console.log("Error updating agent status:", error);
    return c.json({ error: "Failed to update agent status" }, 500);
  }
});

// Agent Communication
app.post("/make-server-0c4ad0e5/agents/communicate", async (c) => {
  try {
    const { fromAgent, toAgent, message, protocol } = await c.req.json();
    const communicationId = crypto.randomUUID();
    const communication = {
      id: communicationId,
      fromAgent,
      toAgent,
      message,
      protocol,
      timestamp: new Date().toISOString()
    };
    
    // Store communication history
    const communications = await kv.get("agent_communications") || [];
    await kv.set("agent_communications", [...communications, communication]);
    
    return c.json({ success: true, communicationId });
  } catch (error) {
    console.log("Error processing agent communication:", error);
    return c.json({ error: "Failed to process communication" }, 500);
  }
});

// Project State Management
app.get("/make-server-0c4ad0e5/project/state", async (c) => {
  try {
    const projectState = await kv.get("project_state") || {
      currentFile: null,
      openFiles: [],
      activeAgents: [],
      memoryContext: {},
      lastActivity: new Date().toISOString()
    };
    return c.json({ projectState });
  } catch (error) {
    console.log("Error fetching project state:", error);
    return c.json({ error: "Failed to fetch project state" }, 500);
  }
});

app.post("/make-server-0c4ad0e5/project/state", async (c) => {
  try {
    const state = await c.req.json();
    await kv.set("project_state", { ...state, lastActivity: new Date().toISOString() });
    return c.json({ success: true });
  } catch (error) {
    console.log("Error saving project state:", error);
    return c.json({ error: "Failed to save project state" }, 500);
  }
});

// Chat/AI Interaction
app.post("/make-server-0c4ad0e5/chat", async (c) => {
  try {
    const { message, agentId, context } = await c.req.json();
    
    // Store chat history
    const chatHistory = await kv.get("chat_history") || [];
    const chatEntry = {
      id: crypto.randomUUID(),
      message,
      agentId,
      context,
      timestamp: new Date().toISOString(),
      response: "This is a simulated AI response. In production, this would integrate with your AI models."
    };
    
    await kv.set("chat_history", [...chatHistory, chatEntry]);
    
    return c.json({ 
      success: true, 
      response: chatEntry.response,
      chatId: chatEntry.id 
    });
  } catch (error) {
    console.log("Error processing chat:", error);
    return c.json({ error: "Failed to process chat" }, 500);
  }
});

// Analytics and Metrics
app.get("/make-server-0c4ad0e5/analytics/usage", async (c) => {
  try {
    const usage = await kv.get("usage_analytics") || {
      totalQueries: 0,
      activeAgents: 0,
      memoryUsage: 0,
      lastReset: new Date().toISOString()
    };
    return c.json({ usage });
  } catch (error) {
    console.log("Error fetching analytics:", error);
    return c.json({ error: "Failed to fetch analytics" }, 500);
  }
});

Deno.serve(app.fetch);