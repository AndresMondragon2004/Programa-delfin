import React, { useState, useCallback, useRef } from 'react';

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

const STEP_ICONS = ['\uD83D\uDDBC\uFE0F', '\u26AA', '\u2B1B', '\uD83D\uDD27'];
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
          isActive
            ? 'ring-2 ring-oro/50 scale-105 z-10'
            : 'hover:scale-[1.02] hover:border-oro/30'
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
      {/* HEADER */}
      <header className="relative border-b border-white/5 bg-surface-light/80 backdrop-blur-md">
        <div className="absolute inset-x-0 top-0 h-0.5 bg-gradient-to-r from-verde via-oro to-verde" />
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-verde to-verde-700 flex items-center justify-center text-xl shadow-lg shadow-verde/20">
                🐬
              </div>
              <div>
                <h1 className="text-xl sm:text-2xl font-bold tracking-tight">
                  <span className="text-white">Delfín</span>{' '}
                  <span className="text-oro">Vision Lab</span>
                </h1>
                <p className="text-[11px] text-gray-500 tracking-wider uppercase">
                  Pipeline Clásico · HOG + Hu + KNN
                </p>
              </div>
            </div>
            <div className="hidden sm:flex items-center gap-2 text-xs text-gray-400">
              <span className="w-2 h-2 rounded-full bg-verde-400 animate-pulse" />
              <span>API Conectada</span>
            </div>
          </div>
        </div>
      </header>

      {/* MAIN */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6">
        {/* TOP GRID */}
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          {/* LEFT - Controls */}
          <div className="lg:col-span-2 space-y-5">
            {/* Upload Zone */}
            <div
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onClick={() => fileInputRef.current?.click()}
              className={`upload-zone p-8 text-center transition-all duration-300 ${
                dragActive ? 'upload-zone-active' : ''
              } ${state.loading ? 'pointer-events-none opacity-60' : ''} ${
                state.imagePreview ? 'border-verde/30 bg-verde/5' : 'border-white/10'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleInputChange}
                className="hidden"
              />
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
                  <div className="w-16 h-16 mx-auto rounded-2xl bg-oro/10 border border-oro/20 flex items-center justify-center text-3xl">
                    📤
                  </div>
                  <div>
                    <p className="text-sm font-medium text-gray-300">Arrastra tu imagen aquí</p>
                    <p className="text-xs text-gray-500 mt-1">o haz clic para seleccionar · JPG, PNG, BMP</p>
                  </div>
                </div>
              )}
            </div>

            {/* Controls Card */}
            <div className="glass-card p-5 space-y-5">
              <div className="flex items-center gap-2 text-sm font-semibold text-gray-300">
                <span>🎛️</span>
                <span>Parámetros del Pipeline</span>
              </div>

              {/* Invert Otsu Toggle */}
              <div className="flex items-center justify-between py-2">
                <div>
                  <p className="text-sm text-gray-300">Invertir Otsu</p>
                  <p className="text-[11px] text-gray-500">THRESH_BINARY_INV</p>
                </div>
                <button
                  onClick={() => setInvertOtsu((v) => !v)}
                  className={`relative w-12 h-6 rounded-full transition-colors duration-300 ${
                    invertOtsu ? 'bg-verde' : 'bg-white/10'
                  }`}
                >
                  <span
                    className={`absolute top-0.5 left-0.5 w-5 h-5 rounded-full bg-white shadow-md transition-transform duration-300 ${
                      invertOtsu ? 'translate-x-6' : 'translate-x-0'
                    }`}
                  />
                </button>
              </div>

              <div className="h-px bg-white/5" />

              {/* K-Vecinos Slider */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-gray-300">K-Vecinos</p>
                  <span className="text-xs font-mono text-oro font-bold">{kNeighbors}</span>
                </div>
                <input
                  type="range" min="1" max="15" step="1" value={kNeighbors}
                  onChange={(e) => setKNeighbors(parseInt(e.target.value, 10))}
                  className="w-full h-1.5 rounded-full appearance-none cursor-pointer bg-white/10
                    [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:h-4
                    [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-oro [&::-webkit-slider-thumb]:shadow-lg
                    [&::-webkit-slider-thumb]:shadow-oro/30 [&::-webkit-slider-thumb]:cursor-pointer
                    [&::-webkit-slider-thumb]:transition-transform [&::-webkit-slider-thumb]:hover:scale-110"
                />
                <div className="flex justify-between text-[10px] text-gray-600">
                  <span>1 (Estricto)</span>
                  <span>15 (Suave)</span>
                </div>
              </div>

              <div className="h-px bg-white/5" />

              {/* Distance Threshold Slider */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-gray-300">Umbral de Distancia</p>
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-mono text-oro font-bold">{distanceThreshold.toFixed(1)}</span>
                    <button onClick={() => setDistanceThreshold(15.0)} className="text-[10px] text-gray-500 hover:text-gray-300 transition-colors" title="Restablecer">
                      ↺
                    </button>
                  </div>
                </div>
                <input
                  type="range" min="1" max="50" step="0.5" value={distanceThreshold}
                  onChange={(e) => setDistanceThreshold(parseFloat(e.target.value))}
                  className="w-full h-1.5 rounded-full appearance-none cursor-pointer bg-white/10
                    [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:h-4
                    [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-oro [&::-webkit-slider-thumb]:shadow-lg
                    [&::-webkit-slider-thumb]:shadow-oro/30 [&::-webkit-slider-thumb]:cursor-pointer
                    [&::-webkit-slider-thumb]:transition-transform [&::-webkit-slider-thumb]:hover:scale-110"
                />
                <div className="flex justify-between text-[10px] text-gray-600">
                  <span>1.0 (Estricto)</span>
                  <span>50.0 (Permisivo)</span>
                </div>
              </div>

              {state.result && (
                <button
                  onClick={handleReclassify} disabled={state.loading}
                  className="w-full py-2.5 rounded-xl bg-gradient-to-r from-verde to-verde-700 text-white text-sm font-semibold
                    hover:from-verde-700 hover:to-verde transition-all duration-300 disabled:opacity-50 shadow-lg shadow-verde/20"
                >
                  {state.loading ? 'Procesando...' : '🔄 Re-clasificar'}
                </button>
              )}
            </div>
          </div>

          {/* RIGHT - Results */}
          <div className="lg:col-span-3">
            <div className="glass-card p-5 h-full flex flex-col">
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2 text-sm font-semibold text-gray-300">
                  <span>📊</span>
                  <span>Resultados de Inferencia</span>
                </div>
                {state.result && (
                  <span className="text-[10px] text-gray-500">
                    {(state.result.bounding_box?.w || 0) * (state.result.bounding_box?.h || 0)} px²
                  </span>
                )}
              </div>

              {/* Loading */}
              {state.loading && (
                <div className="flex flex-col items-center justify-center flex-1 gap-4 py-16">
                  <div className="relative w-16 h-16">
                    <div className="absolute inset-0 rounded-full border-2 border-verde/20" />
                    <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-verde animate-spin" />
                    <div className="absolute inset-2 rounded-full bg-verde/10 flex items-center justify-center text-xl">
                      🧠
                    </div>
                  </div>
                  <div className="text-center">
                    <p className="text-sm text-gray-300 font-medium">Procesando imagen...</p>
                    <p className="text-xs text-gray-500 mt-1">Pipeline clásico en ejecución</p>
                  </div>
                  <div className="flex gap-3 mt-2">
                    {['Carga', 'Filtros', 'Segm.', 'Clasif.'].map((step, i) => (
                      <div key={step} className="flex items-center gap-1.5">
                        <div className="w-2 h-2 rounded-full bg-verde-400 animate-pulse" style={{ animationDelay: `${i * 200}ms` }} />
                        <span className="text-[10px] text-gray-500">{step}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Error */}
              {state.error && !state.loading && (
                <div className="flex flex-col items-center justify-center flex-1 gap-4 py-16">
                  <div className="w-16 h-16 rounded-full bg-red-500/10 border border-red-500/20 flex items-center justify-center text-3xl">❌</div>
                  <div className="text-center">
                    <p className="text-sm text-red-400 font-medium">Error de clasificación</p>
                    <p className="text-xs text-gray-500 mt-1 max-w-xs">{state.error}</p>
                  </div>
                </div>
              )}

              {/* Empty */}
              {!state.loading && !state.error && !state.result && (
                <div className="flex flex-col items-center justify-center flex-1 gap-4 py-16">
                  <div className="w-20 h-20 rounded-full bg-gradient-to-br from-verde/10 to-oro/10 border border-verde/20 flex items-center justify-center text-4xl opacity-50">🐬</div>
                  <div className="text-center">
                    <p className="text-sm text-gray-400 font-medium">Esperando imagen</p>
                    <p className="text-xs text-gray-600 mt-1 max-w-xs">Sube una imagen para ver los resultados del pipeline de clasificación</p>
                  </div>
                </div>
              )}

              {/* Results */}
              {state.result && !state.loading && (
                <div className="space-y-4 animate-slide-up flex-1">
                  <div className="relative rounded-xl overflow-hidden bg-black/40 border border-white/5">
                    <img
                      src={`data:image/png;base64,${state.result.final_image}`}
                      alt="Resultado con bounding box"
                      className="w-full h-64 sm:h-72 object-contain"
                    />
                    <div className="absolute top-3 right-3">
                      <span
                        className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-bold backdrop-blur-md shadow-lg animate-fade-in ${
                          state.result.is_known
                            ? 'bg-verde/20 text-verde-300 border border-verde/30 shadow-verde/20'
                            : 'bg-red-500/20 text-red-300 border border-red-500/30 shadow-red-500/20'
                        }`}
                      >
                        <span className={`w-1.5 h-1.5 rounded-full ${state.result.is_known ? 'bg-verde-300' : 'bg-red-300'}`} />
                        {state.result.is_known ? 'ACEPTADO' : 'DESCONOCIDO'}
                      </span>
                    </div>
                    {state.result.bounding_box && (
                      <div className="absolute bottom-3 left-3 bg-black/60 backdrop-blur-sm rounded-lg px-3 py-1.5 text-[10px] text-gray-300 border border-white/5">
                        bbox: ({state.result.bounding_box.x}, {state.result.bounding_box.y}) · {state.result.bounding_box.w}×{state.result.bounding_box.h}
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-3 gap-3">
                    <div className="bg-white/5 rounded-xl p-3 text-center border border-white/5">
                      <p className="text-[10px] text-gray-500 uppercase tracking-wider">Clase</p>
                      <p className={`text-sm font-bold mt-1 truncate ${state.result.is_known ? 'text-verde-300' : 'text-red-300'}`}>
                        {state.result.predicted_class}
                      </p>
                    </div>
                    <div className="bg-white/5 rounded-xl p-3 text-center border border-white/5">
                      <p className="text-[10px] text-gray-500 uppercase tracking-wider">Confianza</p>
                      <p className="text-sm font-bold mt-1 text-oro">{state.result.confidence.toFixed(1)}%</p>
                      <div className="mt-1.5 h-1 rounded-full bg-white/5 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-1000 ${
                            state.result.is_known ? 'bg-gradient-to-r from-verde to-verde-400' : 'bg-gradient-to-r from-red-500 to-red-400'
                          }`}
                          style={{ width: `${Math.min(state.result.confidence, 100)}%` }}
                        />
                      </div>
                    </div>
                    <div className="bg-white/5 rounded-xl p-3 text-center border border-white/5">
                      <p className="text-[10px] text-gray-500 uppercase tracking-wider">Distancia</p>
                      <p className="text-sm font-bold mt-1 text-gray-200 font-mono">{state.result.manhattan_distance}</p>
                      <p className="text-[10px] text-gray-600 mt-0.5">K={state.result.k_neighbors} · umbral: {state.result.distance_threshold}</p>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* PIPELINE INSPECTOR */}
        <div className="glass-card p-5">
          <div className="flex items-center gap-2 mb-4">
            <span>🔬</span>
            <span className="text-sm font-semibold text-gray-300">Pipeline Inspector</span>
            <span className="text-[10px] text-gray-500 ml-auto">
              {state.result?.pipeline_steps?.length || 0} pasos · Haz clic para ampliar
            </span>
          </div>
          {state.result?.pipeline_steps ? (
            <div className="flex gap-3 overflow-x-auto pb-2">
              {state.result.pipeline_steps.map((step, index) => renderStepCard(step, index))}
              <div className="flex-shrink-0 flex items-center">
                <div className="w-12 h-12 rounded-full bg-gradient-to-br from-verde/20 to-oro/20 border border-verde/30 flex items-center justify-center">
                  <span className="text-lg">🎯</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex items-center justify-center py-8 text-gray-600 text-sm">
              <p>Las imágenes intermedias del pipeline aparecerán aquí después de clasificar</p>
            </div>
          )}
        </div>
      </main>

      {/* FOOTER */}
      <footer className="border-t border-white/5 mt-8 py-4">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between text-[11px] text-gray-600">
            <p>Delfín Vision Lab · Programa Delfín 2026</p>
            <p className="hidden sm:block">Pipeline Clásico · Sin Deep Learning</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
