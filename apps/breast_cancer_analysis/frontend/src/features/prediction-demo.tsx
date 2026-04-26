import React, { useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent, CardDescription, CardFooter } from '../components/ui/card';
import { Button } from '../components/ui/button';
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from '../components/ui/select';
import { Progress } from '../components/ui/progress';
import { Badge } from '../components/ui/badge';
import { rpcCall } from '../api';
import { cn } from '../lib/utils';
import { Play, RefreshCw, ShieldCheck, AlertCircle, Scan, Info } from 'lucide-react';

export function PredictionDemo() {
  const [selectedClass, setSelectedClass] = useState('Benign');
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const runSimulation = async () => {
    setLoading(true);
    setResult(null);
    try {
      console.log('[ACTION_START] simulate_prediction', selectedClass);
      const data = await rpcCall({ func: 'simulate_prediction', args: { image_class: selectedClass } });
      setResult(data);
      console.log('[FETCH_RESPONSE] simulate_prediction', data);
    } catch (error) {
      console.error('[FETCH_ERROR] simulate_prediction', error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <Scan className="h-5 w-5 text-primary" />
            <CardTitle className="font-heading">Inference Simulation Tool</CardTitle>
          </div>
          <CardDescription>
            Select a target pathology class to simulate how the model processes a sample ultrasound image.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="flex flex-col sm:flex-row gap-4 items-end">
            <div className="flex-1 space-y-2">
              <label className="text-sm font-medium text-muted-foreground">Sample Image Category</label>
              <Select value={selectedClass} onValueChange={setSelectedClass}>
                <SelectTrigger>
                  <SelectValue placeholder="Select class" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="Normal">Normal Tissue</SelectItem>
                  <SelectItem value="Benign">Benign Cyst/Mass</SelectItem>
                  <SelectItem value="Malignant">Malignant (High Risk)</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <Button onClick={runSimulation} disabled={loading} className="w-full sm:w-auto min-w-[140px]">
              {loading ? <RefreshCw className="mr-2 h-4 w-4 animate-spin" /> : <Play className="mr-2 h-4 w-4" />}
              Run Analysis
            </Button>
          </div>

          {!result && !loading && (
            <div className="border border-dashed rounded-lg p-12 text-center text-muted-foreground bg-muted/10">
              <Scan className="h-12 w-12 mx-auto mb-4 opacity-20" />
              <p>Ready for input analysis. Select a class and click "Run Analysis".</p>
            </div>
          )}

          {loading && (
            <div className="space-y-4 py-8">
              <div className="flex items-center justify-between text-sm">
                <span>Analyzing acoustic features...</span>
                <span>{Math.floor(Math.random() * 30 + 60)}%</span>
              </div>
              <Progress value={85} className="h-2" />
            </div>
          )}

          {result && (
            <div className="space-y-6 animate-in fade-in slide-in-from-bottom-2 duration-500">
              <div className="flex flex-col md:flex-row gap-6 p-6 rounded-xl border bg-card/50">
                <div className="flex-1 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-lg font-semibold">Diagnosis Result</h3>
                    <Badge 
                      variant={result.prediction === selectedClass ? "default" : "destructive"}
                      className={cn(
                        "text-xs uppercase tracking-wider",
                        result.prediction === 'Malignant' && "bg-rose-500 text-white"
                      )}
                    >
                      {result.prediction}
                    </Badge>
                  </div>
                  
                  <div className="space-y-2">
                    <div className="flex justify-between text-sm">
                      <span className="text-muted-foreground">Confidence Score</span>
                      <span className="font-bold text-primary">{(result.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <Progress value={result.confidence * 100} className="h-3" />
                  </div>

                  <div className="pt-4 flex items-center gap-2 text-sm">
                    {result.is_correct ? (
                      <><ShieldCheck className="h-4 w-4 text-emerald-500" /> <span className="text-emerald-700 font-medium">Model verification successful.</span></>
                    ) : (
                      <><AlertCircle className="h-4 w-4 text-amber-500" /> <span className="text-amber-700 font-medium">Margin of error detected. Refinement required.</span></>
                    )}
                  </div>
                </div>

                <div className="md:w-64 space-y-3">
                  <h4 className="text-xs font-semibold uppercase text-muted-foreground tracking-widest">Probabilities</h4>
                  {Object.entries(result.probabilities).map(([key, val]: [string, any]) => (
                    <div key={key} className="space-y-1">
                      <div className="flex justify-between text-[10px] uppercase font-bold tracking-tighter">
                        <span>{key}</span>
                        <span>{(val * 100).toFixed(0)}%</span>
                      </div>
                      <div className="h-1.5 w-full bg-muted rounded-full overflow-hidden">
                        <div 
                          className={cn(
                            "h-full", 
                            key === 'Malignant' ? "bg-rose-400" : "bg-blue-400"
                          )} 
                          style={{ width: `${val * 100}%` }} 
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </CardContent>
        <CardFooter className="bg-muted/30 border-t py-3">
          <p className="text-[10px] text-muted-foreground flex items-center">
            <Info className="h-3 w-3 mr-1" /> This is a simulation based on pre-trained model statistics. For research purposes only.
          </p>
        </CardFooter>
      </Card>
    </div>
  );
}
