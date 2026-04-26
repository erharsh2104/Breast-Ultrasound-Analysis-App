import React, { useState, useEffect, useCallback } from 'react';
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '../components/ui/card';
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from '../components/ui/table';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { rpcCall } from '../api';
import { Layers, Zap } from 'lucide-react';

export function ModelComparison() {
  const [data, setData] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  const fetchData = useCallback(async () => {
    setLoading(true);
    try {
      console.log('[FETCH_START] get_model_comparison');
      const results = await rpcCall({ func: 'get_model_comparison' });
      setData(results);
      console.log('[FETCH_RESPONSE] get_model_comparison', results.length, 'rows');
    } catch (error) {
      console.error('[FETCH_ERROR] get_model_comparison', error);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  const metrics = [
    { key: 'Accuracy', color: 'hsl(var(--chart-1))' },
    { key: 'Precision', color: 'hsl(var(--chart-2))' },
    { key: 'Recall', color: 'hsl(var(--chart-3))' },
    { key: 'F1 Score', color: 'hsl(var(--chart-4))' },
  ];

  if (loading) {
    return <div className="h-96 flex items-center justify-center">Loading comparison data...</div>;
  }

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle className="font-heading">Metric Comparison by Model</CardTitle>
          <CardDescription>Visualizing performance across key metrics from the BUSI study.</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="h-[400px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="Method" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <Tooltip 
                  contentStyle={{ backgroundColor: 'white', borderRadius: '8px', border: '1px solid #e2e8f0' }}
                />
                <Legend />
                {metrics.map(m => (
                  <Bar key={m.key} dataKey={m.key} fill={m.color} radius={[4, 4, 0, 0]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="font-heading text-xl">Detailed Results Table</CardTitle>
          <CardDescription>Comprehensive metrics for all evaluated model configurations.</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Model Architecture / Strategy</TableHead>
                  <TableHead className="text-right">Accuracy</TableHead>
                  <TableHead className="text-right">Precision</TableHead>
                  <TableHead className="text-right">Recall</TableHead>
                  <TableHead className="text-right">F1 Score</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.map((row, idx) => (
                  <TableRow key={idx}>
                    <TableCell className="font-medium">
                      <div className="flex items-center gap-2">
                        {row.Method && row.Method.includes('DS-CNN') ? <Zap className="h-4 w-4 text-amber-500" /> : <Layers className="h-4 w-4 text-blue-500" />}
                        {row.Method}
                      </div>
                    </TableCell>
                    <TableCell className="text-right font-mono">{(row.Accuracy * 100).toFixed(1)}%</TableCell>
                    <TableCell className="text-right font-mono">{(row.Precision * 100).toFixed(1)}%</TableCell>
                    <TableCell className="text-right font-mono">{(row.Recall * 100).toFixed(1)}%</TableCell>
                    <TableCell className="text-right font-mono">{(row['F1 Score'] * 100).toFixed(1)}%</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
