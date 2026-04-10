import { useState } from 'react';

export default function App() {
  const [dimensions, setDimensions] = useState({ width_ft: 30, height_ft: 50 });
  const [blueprintImage, setBlueprintImage] = useState<string | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);

  const handleGenerate = async () => {
    setIsGenerating(true);
    try {
      const response = await fetch('/api/tools/generate-floorplan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dimensions),
      });

      const data = await response.json();
      
      if (data.status === 'success') {
        setBlueprintImage(data.image_data);
      }
    } catch (error) {
      console.error("Inference failed:", error);
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div 
      className="min-h-screen relative flex items-center justify-center p-6 bg-cover bg-center"
      style={{ backgroundImage: `url('/arch_bg.png')` }}
    >
      {/* Dark overlay for readability */}
      <div className="absolute inset-0 bg-black/70 backdrop-blur-sm z-0"></div>

      <div className="z-10 w-full max-w-5xl flex flex-col items-center gap-10">
        
        {/* Header */}
        <div className="text-center space-y-4">
          <h1 className="text-5xl md:text-6xl font-extrabold tracking-tight neon-text uppercase">
            ArchitectXpert
          </h1>
          <p className="text-xl text-blue-200/80 font-light tracking-wide">
            Neural Floorplan Generation System
          </p>
        </div>

        <div className="w-full flex flex-col md:flex-row gap-8 items-start justify-center">
          
          {/* Controls Panel */}
          <div className="glass-panel p-8 rounded-2xl w-full md:w-1/3 flex flex-col gap-6">
            <h2 className="text-2xl text-white font-semibold mb-2">Parameters</h2>
            
            <div className="flex flex-col gap-2">
              <label className="text-sm text-gray-300 uppercase tracking-widest">Width (Feet)</label>
              <input 
                type="number" 
                value={dimensions.width_ft} 
                onChange={(e) => setDimensions({...dimensions, width_ft: Number(e.target.value)})}
                className="bg-black/50 border border-blue-500/30 text-blue-100 p-4 rounded-xl focus:outline-none focus:border-blue-400 focus:ring-2 focus:ring-blue-500/50 transition-all font-mono text-lg"
              />
            </div>

            <div className="flex flex-col gap-2">
              <label className="text-sm text-gray-300 uppercase tracking-widest">Height (Feet)</label>
              <input 
                type="number" 
                value={dimensions.height_ft} 
                onChange={(e) => setDimensions({...dimensions, height_ft: Number(e.target.value)})}
                className="bg-black/50 border border-blue-500/30 text-blue-100 p-4 rounded-xl focus:outline-none focus:border-blue-400 focus:ring-2 focus:ring-blue-500/50 transition-all font-mono text-lg"
              />
            </div>

            <button 
              onClick={handleGenerate}
              disabled={isGenerating}
              className={`mt-4 neon-button flex justify-center items-center gap-3 ${isGenerating ? 'opacity-80 cursor-wait' : 'hover:scale-105'}`}
            >
              {isGenerating ? (
                <>
                  <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                  </svg>
                  Processing...
                </>
              ) : "Initialize Generation"}
            </button>
          </div>

          {/* Render Canvas */}
          <div className="glass-panel p-2 rounded-2xl w-full md:w-2/3 aspect-square flex flex-col items-center justify-center relative overflow-hidden group">
            {isGenerating && (
              <div className="absolute inset-0 bg-blue-900/20 backdrop-blur-md flex flex-col gap-4 items-center justify-center z-20">
                <div className="w-16 h-16 border-4 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
                <p className="text-blue-300 font-mono animate-pulse">Running Neural Inference...</p>
              </div>
            )}
            
            {blueprintImage ? (
              <div className="w-full h-full relative p-4">
                <img 
                  src={blueprintImage} 
                  alt="AI Generated Blueprint" 
                  className="w-full h-full object-contain rounded-xl shadow-2xl animate-[fadeIn_1s_ease-out]"
                />
                
                {/* Scanner effect line for aesthetics */}
                <div className="absolute top-0 left-0 w-full h-1 bg-cyan-400 opacity-50 blur-[2px] animate-[scan_4s_ease-in-out_infinite]" />
              </div>
            ) : (
              <div className="flex flex-col items-center gap-4 opacity-50 select-none">
                <svg className="w-24 h-24 text-gray-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1} d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
                </svg>
                <span className="text-gray-400 font-mono tracking-widest uppercase">System Standby</span>
              </div>
            )}
          </div>

        </div>
      </div>
      
      {/* Inline styles for custom react keyframes since tailwind v3 arbitrary animation can be tricky */}
      <style>{`
        @keyframes fadeIn {
          from { opacity: 0; transform: scale(0.95); }
          to { opacity: 1; transform: scale(1); }
        }
        @keyframes scan {
          0%, 100% { top: 0; opacity: 0; }
          10% { opacity: 0.8; }
          90% { opacity: 0.8; }
          50% { top: 100%; opacity: 0; }
        }
      `}</style>
    </div>
  );
}
