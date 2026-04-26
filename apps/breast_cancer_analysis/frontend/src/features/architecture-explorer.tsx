import React, { useState, useEffect, useCallback } from 'react';
import { Card, CardHeader, CardTitle, CardContent, CardDescription, CardFooter } from '../components/ui/card';
import { Button } from '../components/ui/button';
import { Badge } from '../components/ui/badge';
import { rpcCall } from '../api';
import { cn } from '../lib/utils';
import { Check, Info, Cpu, Layers, Zap } from 'lucide-react';

export function ArchitectureExplorer() {
  const [activeType, setActiveType] = useState('PlainCNN');
  const [info, setInfo] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const fetchInfo = useCallback(async (type: string) => {
    setLoading(true);
    try {
      const result = await rpcCall({ func: 'get_model_architecture_info', args: { model_type: type } });
      setInfo(result);
    } catch (error) {
      console.error('Error fetching architecture info:', error);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchInfo(activeType);
  }, [activeType, fetchInfo]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap gap-4">
        <Button 
          variant={activeType === 'PlainCNN' ? 'default' : 'outline'}
          onClick={() => setActiveType('PlainCNN')}
          className="flex-1 max-w-[200px]"
        >
          <Layers className="mr-2 h-4 w-4" />
          Standard CNN
        </Button>
        <Button 
          variant={activeType === 'DSCNN' ? 'default' : 'outline'}
          onClick={() => setActiveType('DSCNN')}
          className="flex-1 max-w-[200px]"
        >
          <Zap className="mr-2 h-4 w-4" />
          Depthwise Separable
        </Button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="md:col-span-2 space-y-6">
          <Card className="overflow-hidden">
            <div className="h-2 bg-primary" />
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="font-heading text-2xl">{info?.name}</CardTitle>
                <Badge variant="secondary" className="px-3 py-1">
                  {info?.efficiency}
                </Badge>
              </div>
              <CardDescription className="text-lg mt-2">
                {info?.description}
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                <h4 className="font-semibold text-sm uppercase tracking-wider text-muted-foreground">Key Technical Features</h4>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {info?.key_features.map((feature: string, i: number) => (
                    <div key={i} className="flex items-start gap-2 p-3 rounded-lg bg-muted/30 border border-border">
                      <Check className="h-5 w-5 text-emerald-500 mt-0.5 shrink-0" />
                      <span className="text-sm">{feature}</span>
                    </div>
                  ))}
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm font-semibold uppercase tracking-wider">Comparative Scale</CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">
              <div className="space-y-2">
                <div className="flex justify-between text-sm font-medium">
                  <span>Parameter Count</span>
                  <span className="text-primary">{info?.parameters_scale}</span>
                </div>
                <div className="h-2 w-full bg-muted rounded-full overflow-hidden">
                  <div 
                    className={cn(
                      "h-full transition-all duration-500",
                      activeType === 'PlainCNN' ? "w-full bg-blue-500" : "w-1/4 bg-emerald-500"
                    )} 
                  />
                </div>
              </div>
              <div className="space-y-2">
                <div className="flex justify-between text-sm font-medium">
                  <span>Computational Efficiency</span>
                  <span className="text-primary">{info?.efficiency}</span>
                </div>
                <div className="h-2 w-full bg-muted rounded-full overflow-hidden">
                  <div 
                    className={cn(
                      "h-full transition-all duration-500",
                      activeType === 'PlainCNN' ? "w-1/3 bg-blue-500" : "w-full bg-emerald-500"
                    )} 
                  />
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="space-y-6">
          <Card className="bg-primary/5 border-primary/20">
            <CardHeader>
              <div className="rounded-full bg-primary/10 p-3 w-fit mb-2">
                <Cpu className="h-6 w-6 text-primary" />
              </div>
              <CardTitle className="font-heading">Architectural Insight</CardTitle>
            </CardHeader>
            <CardContent className="text-sm text-muted-foreground leading-relaxed">
              {activeType === 'PlainCNN' ? (
                "Plain CNNs are the workhorses of computer vision. However, for medical devices and mobile healthcare apps, their memory footprint and latency can be prohibitive. Each layer's complexity grows quadratically with filter size and channel count."
              ) : (
                "Depthwise Separable convolutions break the traditional process into two stages. First, a spatial-only filter (depthwise) followed by a 1x1 channel-wise combination (pointwise). This produces nearly identical results with a fraction of the compute."
              )}
            </CardContent>
            <CardFooter>
              <Button variant="ghost" className="w-full text-primary" size="sm">
                <Info className="mr-2 h-4 w-4" />
                Read Whitepaper
              </Button>
            </CardFooter>
          </Card>

          <div className="rounded-xl border border-dashed border-border p-6 flex flex-col items-center justify-center text-center space-y-4">
            <div className="h-32 w-full bg-muted/20 rounded flex items-center justify-center border">
              <span className="text-xs text-muted-foreground uppercase tracking-widest italic">Diagram Placeholder</span>
            </div>
            <p className="text-xs text-muted-foreground">Visualization of {info?.name} layer connections</p>
          </div>
        </div>
      </div>
    </div>
  );
}
