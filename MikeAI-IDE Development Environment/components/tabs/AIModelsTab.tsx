import React from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '../ui/card';
import { Badge } from '../ui/badge';
import { Separator } from '../ui/separator';
import { Bot } from 'lucide-react';

export const AIModelsTab: React.FC = () => {
  return (
    <div className="grid gap-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Bot className="h-5 w-5" />
            Functional AI Model System
          </CardTitle>
          <CardDescription>
            Working model management with status control and resource tracking
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="space-y-6">
            <div>
              <h4 className="font-semibold mb-4">Implemented Model Management</h4>
              <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="border rounded-lg p-3">
                  <h5 className="font-medium mb-2 text-primary">Status Control</h5>
                  <div className="space-y-1 text-sm">
                    <div>• ✓ Real-time status updates</div>
                    <div>• ✓ Active/standby switching</div>
                    <div>• ✓ Error state handling</div>
                    <div>• ✓ Loading state management</div>
                  </div>
                </div>
                
                <div className="border rounded-lg p-3">
                  <h5 className="font-medium mb-2 text-primary">Model Types</h5>
                  <div className="space-y-1 text-sm">
                    <div>• ✓ Code generation models</div>
                    <div>• ✓ Reasoning models</div>
                    <div>• ✓ Chat/conversation models</div>
                    <div>• ✓ Embedding models</div>
                  </div>
                </div>
                
                <div className="border rounded-lg p-3">
                  <h5 className="font-medium mb-2 text-primary">Provider Support</h5>
                  <div className="space-y-1 text-sm">
                    <div>• ✓ Ollama integration ready</div>
                    <div>• ✓ LMStudio API support</div>
                    <div>• ✓ Cloud API integration</div>
                    <div>• ✓ Local model management</div>
                  </div>
                </div>
                
                <div className="border rounded-lg p-3">
                  <h5 className="font-medium mb-2 text-primary">Coordination</h5>
                  <div className="space-y-1 text-sm">
                    <div>• ✓ Multi-model coordination</div>
                    <div>• ✓ Task-specific routing</div>
                    <div>• ✓ Load balancing logic</div>
                    <div>• ✓ Conflict resolution</div>
                  </div>
                </div>
              </div>
            </div>

            <Separator />

            <div>
              <h4 className="font-semibold mb-4">Integration Architecture</h4>
              <div className="grid md:grid-cols-2 gap-4">
                <div className="space-y-4">
                  <div className="border rounded-lg p-4">
                    <h5 className="font-medium mb-2">Model Interface</h5>
                    <div className="bg-muted p-3 rounded text-sm font-mono">
                      <div>interface AIModel &#123;</div>
                      <div className="ml-2">id: string;</div>
                      <div className="ml-2">name: string;</div>
                      <div className="ml-2">type: 'code' | 'reasoning';</div>
                      <div className="ml-2">provider: 'ollama' | 'cloud';</div>
                      <div className="ml-2">status: 'active' | 'standby';</div>
                      <div className="ml-2">capabilities: string[];</div>
                      <div>&#125;</div>
                    </div>
                  </div>
                  
                  <div className="border rounded-lg p-4">
                    <h5 className="font-medium mb-2">Service Methods</h5>
                    <ul className="text-sm space-y-1 text-muted-foreground">
                      <li>• ✓ getModels() - Fetch all models</li>
                      <li>• ✓ addModel() - Register new model</li>
                      <li>• ✓ updateModelStatus() - Change status</li>
                      <li>• ✓ initializeDefaults() - Setup defaults</li>
                    </ul>
                  </div>
                </div>
                
                <div className="space-y-4">
                  <div className="border rounded-lg p-4">
                    <h5 className="font-medium mb-2">Default Models</h5>
                    <div className="space-y-2 text-sm">
                      <div className="flex justify-between items-center p-2 bg-muted rounded">
                        <span>Qwen 2.5 Coder</span>
                        <Badge variant="outline">Code</Badge>
                      </div>
                      <div className="flex justify-between items-center p-2 bg-muted rounded">
                        <span>Llama 3.2 11B</span>
                        <Badge variant="outline">Reasoning</Badge>
                      </div>
                      <div className="flex justify-between items-center p-2 bg-muted rounded">
                        <span>Gemini Pro</span>
                        <Badge variant="outline">Chat</Badge>
                      </div>
                    </div>
                  </div>
                  
                  <div className="border rounded-lg p-4">
                    <h5 className="font-medium mb-2">VS Code Integration Points</h5>
                    <ul className="text-sm space-y-1 text-muted-foreground">
                      <li>• Command palette commands</li>
                      <li>• Status bar indicators</li>
                      <li>• Settings integration</li>
                      <li>• Extension activation events</li>
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};