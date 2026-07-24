content = r'''import React, { useState, useCallback, useRef } from 'react';

const API_URL = '/api/classify';

const INITIAL_STATE = {
  loading: false,
  error: null,
  result: null,
  imagePreview: null,
};

const readFileAsDataURL = (file) =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });

const STEP_ICONS = ['\U0001F5BC\uFE0F', '\u26AA', '\u2B1B', '\U0001F527'];
const STEP_NAMES = ['Original', 'Grises', 'Otsu', 'Morfolog\u00eda'];
const STEP_DESCRIPTIONS = [
  'Imagen cruda capturada por el sensor',
  'Conversi\u00f3n a luminancia (1 canal)',
  'Segmentaci\u00f3n por umbral de Otsu',
  'Apertura + Cierre morfol\u00f3gico',
];

export default function App() {
  const [state, setState] = useState(INITIAL_STATE);
  const [invertOtsu, setInvertOtsu] = useState(true);
  const [kNeighbors, setKNeighbors] = useState(5);
  const [distanceThreshold, setDistanceThreshold] = useState(15.0);
  const [dragActive, setDragActive] = useState(false);
  const [activeStep, setActiveStep] = useState(null);
  const fileInputRef = useRef(null);
  const lastFileRef = useRef(null);

  const handleFile = useCallback(async (file) => {
    if (!file || !file.type.startsWith('image/')) return;
    lastFileRef.current = file;
    const preview = await readFileAsDataURL(file);
    setState((prev) => ({ ...prev, imagePreview: preview, loading: true, error: null, result: null }));

    const formData = new FormData();
    formData.append('file', file);
    formData.append('invert_otsu', String(invertOtsu));
    formData.append('k_neighbors', String(kNeighbors));
    formData.append('distance_threshold', String(distanceThreshold));

    try {
      const res = await fetch(API_URL, { method: 'POST', body: formData });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Error del servidor (${res.status})`);
      }
      const data = await res.json();
      setState((prev) => ({ ...prev, loading: false, result: data }));
    } catch (err) {
      setState((prev) => ({ ...prev, loading: false, error: err.message }));
    }
  }, [invertOtsu, kNeighbors, distanceThreshold]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    setDragActive(true);
  }, []);

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    setDragActive(false);
  }, []);

  const handleInputChange = (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  };

  const handleReclassify = () => {
    if (lastFileRef.current) handleFile(lastFileRef.current);
  };

  const renderStepCard = (step, index) => {
    const isActive = activeStep === index;
    return (
      <button
        key={step.label}
        onClick={() => setActiveStep(isActive ? null : index)}
        className={`flex-shrink-0 w-44 glass-card overflow-hidden transition-all duration-300 ${
          isActive ? 'ring-2 ring-oro/50 scale-105 z-10' : 'hover:scale-[1.02] hover:border-oro/30'
        }`}
      >
        <div className="relative w-full aspect-square bg-black/40">
          <img
            src={`data:image/png;base64,${step.data}`}
            alt={step.label}
            className="w-full h-full object-contain"
          />
          <div className="absolute top-1.5 left-1.5 bg-black/60 backdrop-blur-sm text-[10px] px-2 py-0.5 rounded-full text-oro">
            {STEP_ICONS[index]} Paso {index + 1}
          </div>
        </div>
        <div className="p-2.5 text-left">
          <p className="text-xs font-semibold text-white truncate">{STEP_NAMES[index]}</p>
          <p className="text-[10px] text-gray-400 mt-0.5 leading-tight">{STEP_DESCRIPTIONS[index]}</p>
        </div>
        {isActive && (
          <div className="px-2.5 pb-2.5 animate-fade-in">
            <div className="h-px bg-gradient-to-r from-transparent via-oro/30 to-transparent mb-2" />
            <img
              src={`data:image/png;base64,${step.data}`}
              alt={`${step.label} detalle`}
              className="w-full h-32 object-contain rounded-lg bg-black/30"
            />
          </div>
        )}
      </button>
    );
  };

  return (
    <div className="min-h-screen bg-surface">
      <header className="relative border-b border-white/5 bg-surface-light/80 backdrop-blur-md">
        <div className="absolute inset-x-0 top-0 h-0.5 bg-gradient-to-r from-verde via-oro to-verde" />
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-verde to-verde-700 flex items-center justify-center text-xl shadow-lg shadow-verde/20">\U0001F42C</div>
              <div>
                <h1 className="text-xl sm:text-2xl font-bold tracking-tight">
                  <span className="text-white">Delf\u00edn</span> <span className="text-oro">Vision Lab</span>
                </h1>
                <p className="text-[11px] text-gray-500 tracking-wider uppercase">Pipeline Cl\u00e1sico \u00b7 HOG + Hu + KNN</p>
              </div>
            </div>
            <div className="hidden sm:flex items-center gap-2 text-xs text-gray-400">
              <span className="w-2 h-2 rounded-full bg-verde-400 animate-pulse" />
              <span>API Conectada</span>
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          <div className="lg:col-span-2 space-y-5">
            <div
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onClick={() => fileInputRef.current?.click()}
              className={`upload-zone p-8 text-center transition-all duration-300 ${dragActive ? 'upload-zone-active' : ''} ${state.loading ? 'pointer-events-none opacity-60' : ''} ${state.imagePreview ? 'border-verde/30 bg-verde/5' : 'border-white/10'}`}
            >
              <input ref={fileInputRef} type="file" accept="image/*" onChange={handleInputChange} className="hidden" />
              {state.imagePreview ? (
                <div className="space-y-3">
                  <div className="relative w-32 h-32 mx-auto rounded-xl overflow-hidden ring-2 ring-verde/30">
                    <img src={state.imagePreview} alt="Preview" className="w-full h-full object-cover" />
                    <div className="absolute inset-0 bg-black/0 hover:bg-black/40 transition-colors flex items-center justify-center">
                      <span className="text-white opacity-0 hover:opacity-100 text-xs font-medium">Cambiar imagen</span>
                    </div>
                  </div>
                  <p className="text-xs text-gray-400">Arrastra una nueva imagen o haz clic para reemplazar</p>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="w-16 h-16 mx-auto rounded-2xl bg-oro/10 border border-oro/20 flex items-center justify-center text-3xl">\U0001F4E4</div>
                  <div>
                    <p className="text-sm font-medium text-gray-300">Arrastra tu imagen aqu\u00ed</p>
                    <p className="text-xs text-gray-500 mt-1">o haz clic para seleccionar \u00b7 JPG, PNG, BMP</p>
                  </div>
                </div>
              )}
            </div>

            <div className="glass-card p-5 space-y-5">
              <div className="flex items-center gap-2 text-sm font-semibold text-gray-300"><span>\U0001F39B\uFE0F</span><span>Par\u00e1metros del Pipeline</span></div>

              <div className="flex items-center justify-between py-2">
                
