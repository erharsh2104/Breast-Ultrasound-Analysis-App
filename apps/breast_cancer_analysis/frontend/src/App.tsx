import React, { useState, useEffect, useCallback } from 'react';
import { 
  LayoutDashboard, 
  BarChart3, 
  Cpu, 
  Scan, 
  Activity, 
  Database, 
  ChevronRight,
  Info,
  CheckCircle2,
  AlertCircle
} from 'lucide-react';
import { 
  SiPytorch, 
  SiReact, 
  SiTailwindcss, 
  SiPython, 
  SiScikitlearn, 
  SiPandas 
} from 'react-icons/si';

import { Button } from './components/ui/button';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from './components/ui/card';
import { Badge } from './components/ui/badge';
import { Separator } from './components/ui/separator';
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from 'recharts';
import { rpcCall } from './api';
import { cn } from './lib/utils';

// Features
import { ModelComparison } from './features/model-comparison';
import { ArchitectureExplorer } from './features/architecture-explorer';
import { PredictionDemo } from './features/prediction-demo';

export default function App() {
  const [activeView, setActiveView] = useState('overview');
  const [summary, setSummary] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    console.log("RENDER_SUCCESS");
    fetchSummary();
  }, []);

  const fetchSummary = async () => {
    try {
      const data = await rpcCall({ func: 'get_analysis_summary' });
      setSummary(data);
    } catch (err) {
      console.error("Failed to fetch summary:", err);
    } finally {
      setLoading(false);
    }
  };

  const navItems = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'comparison', label: 'Model Benchmarks', icon: BarChart3 },
    { id: 'architecture', label: 'Architecture Explorer', icon: Cpu },
    { id: 'demo', label: 'Prediction Demo', icon: Scan },
  ];

  const chartColors = ['#0ea5e9', '#6366f1', '#f43f5e'];

  const renderContent = () => {
    switch (activeView) {
      case 'overview':
        return (
          <div className="space-y-8 animate-in fade-in duration-500">
            {/* Hero Section */}
            <div className="relative rounded-3xl overflow-hidden h-[300px] shadow-xl group">
              <div 
                className="absolute inset-0 bg-cover bg-center transition-transform duration-700 group-hover:scale-105"
                style={{ backgroundImage: "url('./assets/hero-doctor-ultrasound-1.jpg')" }}
              />
              <div className="absolute inset-0 bg-gradient-to-r from-blue-900/90 via-blue-900/40 to-transparent" />
              <div className="relative h-full flex flex-col justify-center px-8 md:px-12 max-w-2xl text-white">
                <Badge className="w-fit mb-4 bg-blue-500/20 hover:bg-blue-500/30 text-blue-100 border-blue-400/30 backdrop-blur-md">
                  Research Dashboard 2026
                </Badge>
                <h1 className="font-heading text-3xl md:text-4xl font-bold tracking-tight mb-4">
                  BUSI Dataset Analysis & Classification
                </h1>
                <p className="text-blue-100/90 text-lg mb-6 leading-relaxed">
                  Exploring high-efficiency Depthwise Separable CNN architectures for enhanced breast cancer screening in ultrasound imaging.
                </p>
                <div className="flex gap-4">
                  <Button onClick={() => setActiveView('comparison')} className="bg-white text-blue-900 hover:bg-blue-50">
                    View Results
                  </Button>
                  <Button variant="outline" className="border-white/30 hover:bg-white/10 text-white">
                    Learn More
                  </Button>
                </div>
              </div>
            </div>

            {/* Quick Stats */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <Card className="border-l-4 border-l-blue-500">
                <CardContent className="pt-6">
                  <div className="flex items-center gap-4">
                    <div className="p-3 bg-blue-50 rounded-xl">
                      <Database className="h-6 w-6 text-blue-600" />
                    </div>
                    <div>
                      <p className="text-sm font-medium text-muted-foreground uppercase tracking-wider">Total Samples</p>
                      <h3 className="text-2xl font-bold">{summary?.total_images || 780}</h3>
                    </div>
                  </div>
                </CardContent>
              </Card>
              <Card className="border-l-4 border-l-indigo-500">
                <CardContent className="pt-6">
                  <div className="flex items-center gap-4">
                    <div className="p-3 bg-indigo-50 rounded-xl">
                      <Activity className="h-6 w-6 text-indigo-600" />
                    </div>
                    <div>
                      <p className="text-sm font-medium text-muted-foreground uppercase tracking-wider">Target Classes</p>
                      <h3 className="text-2xl font-bold">{summary?.classes?.length || 3}</h3>
                    </div>
                  </div>
                </CardContent>
              </Card>
              <Card className="border-l-4 border-l-rose-500">
                <CardContent className="pt-6">
                  <div className="flex items-center gap-4">
                    <div className="p-3 bg-rose-50 rounded-xl">
                      <Scan className="h-6 w-6 text-rose-600" />
                    </div>
                    <div>
                      <p className="text-sm font-medium text-muted-foreground uppercase tracking-wider">Research Focus</p>
                      <h3 className="text-lg font-bold leading-tight">Malignant Recall Optimization</h3>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-5 gap-8">
              {/* Distribution Chart */}
              <Card className="lg:col-span-2">
                <CardHeader>
                  <CardTitle className="font-heading flex items-center gap-2">
                    <Activity className="h-5 w-5 text-primary" />
                    Class Distribution
                  </CardTitle>
                  <CardDescription>Breakdown of BUSI dataset categorization.</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="h-[250px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={summary ? Object.entries(summary.class_distribution).map(([name, value]) => ({ name, value })) : []}
                          cx="50%"
                          cy="50%"
                          innerRadius={60}
                          outerRadius={80}
                          paddingAngle={5}
                          dataKey="value"
                        >
                          {summary && Object.entries(summary.class_distribution).map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={chartColors[index % chartColors.length]} />
                          ))}
                        </Pie>
                        <Tooltip />
                        <Legend verticalAlign="bottom" height={36}/>
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>

              {/* Research Goals */}
              <Card className="lg:col-span-3">
                <CardHeader>
                  <CardTitle className="font-heading flex items-center gap-2">
                    <CheckCircle2 className="h-5 w-5 text-primary" />
                    Research Objectives
                  </CardTitle>
                  <CardDescription>Key milestones and evaluation criteria.</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="space-y-4">
                    {summary?.goals?.map((goal: string, i: number) => (
                      <div key={i} className="flex gap-4 items-start p-4 rounded-xl bg-muted/30 border border-border/50 group hover:bg-muted/50 transition-colors">
                        <div className="h-6 w-6 rounded-full bg-primary/10 text-primary flex items-center justify-center shrink-0 mt-0.5 text-xs font-bold group-hover:bg-primary group-hover:text-white transition-colors">
                          {i + 1}
                        </div>
                        <p className="text-sm text-muted-foreground leading-relaxed group-hover:text-foreground transition-colors">
                          {goal}
                        </p>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </div>
          </div>
        );
      case 'comparison': return <ModelComparison />;
      case 'architecture': return <ArchitectureExplorer />;
      case 'demo': return <PredictionDemo />;
      default: return null;
    }
  };

  return (
    <div className="flex h-screen flex-col md:flex-row bg-slate-50/50">
      {/* Sidebar */}
      <aside className="hidden md:flex w-72 border-r bg-white flex-col relative z-20">
        <div className="p-8">
          <div className="flex items-center gap-3 mb-1">
            <div className="h-8 w-8 rounded-lg bg-blue-600 flex items-center justify-center shadow-lg shadow-blue-200">
              <Activity className="h-5 w-5 text-white" />
            </div>
            <h2 className="font-heading text-xl font-bold tracking-tight text-slate-800">BUSI Analysis</h2>
          </div>
          <p className="text-[10px] text-muted-foreground font-semibold uppercase tracking-[0.2em] ml-11">Medical Intelligence</p>
        </div>
        
        <Separator className="mx-6 w-auto bg-slate-100" />
        
        <nav className="flex-1 px-4 py-8 space-y-1">
          {navItems.map(item => (
            <button
              key={item.id}
              onClick={() => setActiveView(item.id)}
              className={cn(
                "w-full flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-medium transition-all duration-200",
                activeView === item.id 
                  ? "bg-blue-50 text-blue-700 shadow-sm shadow-blue-100" 
                  : "text-slate-500 hover:bg-slate-50 hover:text-slate-700"
              )}
            >
              <item.icon className={cn("h-4 w-4", activeView === item.id ? "text-blue-600" : "text-slate-400")} />
              {item.label}
              {activeView === item.id && <ChevronRight className="h-4 w-4 ml-auto text-blue-400 animate-in slide-in-from-left-2" />}
            </button>
          ))}
        </nav>

        <div className="p-6 mt-auto">
          <Card className="bg-slate-900 text-white overflow-hidden relative">
            <div className="absolute top-0 right-0 w-16 h-16 bg-blue-500/20 blur-2xl rounded-full" />
            <CardContent className="p-4 relative z-10">
              <p className="text-xs text-blue-300 font-semibold mb-3 uppercase tracking-wider">Tech Stack</p>
              <div className="grid grid-cols-3 gap-y-3 gap-x-1">
                <div title="PyTorch" className="flex flex-col items-center gap-1 opacity-80 hover:opacity-100 transition-opacity">
                  <SiPytorch className="h-5 w-5" />
                  <span className="text-[8px] font-bold">PyTorch</span>
                </div>
                <div title="SciKit-Learn" className="flex flex-col items-center gap-1 opacity-80 hover:opacity-100 transition-opacity">
                  <SiScikitlearn className="h-5 w-5" />
                  <span className="text-[8px] font-bold">Sklearn</span>
                </div>
                <div title="Python" className="flex flex-col items-center gap-1 opacity-80 hover:opacity-100 transition-opacity">
                  <SiPython className="h-5 w-5" />
                  <span className="text-[8px] font-bold">Python</span>
                </div>
                <div title="Pandas" className="flex flex-col items-center gap-1 opacity-80 hover:opacity-100 transition-opacity">
                  <SiPandas className="h-5 w-5" />
                  <span className="text-[8px] font-bold">Pandas</span>
                </div>
                <div title="React" className="flex flex-col items-center gap-1 opacity-80 hover:opacity-100 transition-opacity">
                  <SiReact className="h-5 w-5" />
                  <span className="text-[8px] font-bold">React</span>
                </div>
                <div title="Tailwind" className="flex flex-col items-center gap-1 opacity-80 hover:opacity-100 transition-opacity">
                  <SiTailwindcss className="h-5 w-5" />
                  <span className="text-[8px] font-bold">Tailwind</span>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      </aside>

      {/* Mobile Header */}
      <header className="md:hidden border-b bg-white px-4 py-3 flex items-center justify-between sticky top-0 z-50 shadow-sm">
        <div className="flex items-center gap-2">
          <Activity className="h-5 w-5 text-blue-600" />
          <h2 className="font-heading font-bold text-slate-800">BUSI Analysis</h2>
        </div>
        <Badge variant="outline" className="text-[10px]">v1.0.0</Badge>
      </header>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto p-4 md:p-10 pb-24 md:pb-10 bg-mesh relative">
        <div className="max-w-7xl mx-auto">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
            <div>
              <h2 className="text-sm font-semibold text-blue-600 uppercase tracking-widest mb-1">
                {navItems.find(i => i.id === activeView)?.label}
              </h2>
              <h1 className="font-heading text-3xl font-bold tracking-tight text-slate-900">
                {activeView === 'overview' ? 'Dataset Intelligence Overview' : 
                 activeView === 'comparison' ? 'Model Performance Benchmarks' :
                 activeView === 'architecture' ? 'Core Architecture Explorer' :
                 'Inference Simulation'}
              </h1>
            </div>
            <div className="flex items-center gap-2 text-xs font-medium text-slate-500 bg-white px-4 py-2 rounded-full border shadow-sm">
              <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
              Dataset Status: Synced & Verified
            </div>
          </div>

          <Separator className="mb-8" />

          {renderContent()}
        </div>
      </main>

      {/* Mobile Bottom Nav */}
      <nav className="md:hidden fixed bottom-0 left-0 right-0 border-t bg-white flex justify-around py-3 px-2 z-50 shadow-[0_-4px_10px_rgba(0,0,0,0.05)]">
        {navItems.map(item => (
          <button
            key={item.id}
            onClick={() => setActiveView(item.id)}
            className={cn(
              "flex flex-col items-center gap-1 px-3 py-1 text-[10px] font-bold uppercase tracking-tighter transition-colors",
              activeView === item.id ? "text-blue-600" : "text-slate-400"
            )}
          >
            <item.icon className="h-5 w-5" />
            {item.label.split(' ')[0]}
          </button>
        ))}
      </nav>
    </div>
  );
}
