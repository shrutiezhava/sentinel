import { useEffect, useMemo, useState } from "react";
import axios from "axios";
import { motion } from "framer-motion";

type ModelInfo = { version_id: string; model_type: string; timestamp: string };
type ModelsResponse = { models: ModelInfo[]; active: string | null; shadow: string | null; latency: Record<string, { avg_ms: number; p95_ms: number }> };

type PredictResponse = { prediction: string; confidence: number; model_version: string; latency_ms: number; explanation: Record<string, number>; shadow_disagreement: boolean };

const API = "http://localhost:8000";

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="glass rounded-xl p-4">
      <div className="text-xs text-gray-400">{label}</div>
      <div className="text-xl font-semibold">{value}</div>
    </div>
  )
}

function LatencyBadge({ ms }: { ms: number }) {
  const color = ms < 10 ? "text-green-400" : ms < 30 ? "text-yellow-400" : "text-red-400";
  return <div className={`text-xs ${color}`}>latency {ms.toFixed(1)}ms</div>;
}

export function App() {
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [feed, setFeed] = useState<PredictResponse[]>([]);
  const [selected, setSelected] = useState<PredictResponse | null>(null);

  useEffect(() => {
    const load = async () => {
      const res = await axios.get(`${API}/models`);
      setModels(res.data);
    };
    load();
    const t = setInterval(load, 4000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    const t = setInterval(async () => {
      const features = Array.from({ length: 30 }, () => (Math.random() * 2 - 1));
      const res = await axios.post(`${API}/predict`, { features });
      setFeed(prev => [res.data, ...prev].slice(0, 30));
    }, 1200);
    return () => clearInterval(t);
  }, []);

  const activeModel = models?.active;

  return (
    <div className="min-h-screen p-6">
      <header className="mb-6 flex items-center justify-between">
        <div className="text-2xl font-bold">Sentinel</div>
        <div className="opacity-80 text-sm">Active model <span className="font-semibold">{activeModel}</span></div>
      </header>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <section className="lg:col-span-2 space-y-4">
          <div className="glass rounded-2xl p-4">
            <div className="flex items-center justify-between mb-2">
              <div className="text-lg font-semibold">Real-time feed</div>
              <div className="text-xs opacity-60">latest 30</div>
            </div>
            <div className="space-y-2">
              {feed.map((t, i) => (
                <motion.div key={i} initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} className={`rounded-xl p-3 flex items-center justify-between ${t.prediction === "fraud" ? "bg-red-500/10 border border-red-500/30" : "bg-emerald-500/10 border border-emerald-500/30"}`} onClick={() => setSelected(t)}>
                  <div className="flex items-center gap-3">
                    <div className={`w-2 h-2 rounded-full ${t.prediction === "fraud" ? "bg-red-400" : "bg-emerald-400"}`} />
                    <div className="text-sm">{t.prediction}</div>
                    <div className="text-xs opacity-70">confidence {(t.confidence * 100).toFixed(1)}%</div>
                    <div className="text-xs opacity-70">model {t.model_version}</div>
                  </div>
                  <LatencyBadge ms={t.latency_ms} />
                </motion.div>
              ))}
              {feed.length === 0 && <div className="text-sm opacity-60">No transactions yet — stream will appear here.</div>}
            </div>
          </div>
          {selected && (
            <div className="glass rounded-2xl p-4">
              <div className="font-semibold mb-2">Transaction inspector</div>
              <div className="text-sm mb-2">Decision {selected.prediction} with confidence {(selected.confidence * 100).toFixed(1)}%</div>
              <div className="text-sm mb-4">Disagreement {selected.shadow_disagreement ? "yes" : "no"}</div>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                {Object.entries(selected.explanation).map(([k, v]) => (
                  <div key={k} className="rounded-lg bg-white/5 p-2">
                    <div className="text-xs opacity-70">{k}</div>
                    <div className="text-sm">{v.toFixed(3)}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
        <aside className="space-y-4">
          <div className="glass rounded-2xl p-4">
            <div className="font-semibold mb-3">Model comparison</div>
            <div className="space-y-3">
              {models?.models.map(m => {
                const latency = models.latency[m.version_id];
                const isActive = models.active === m.version_id;
                const isShadow = models.shadow === m.version_id;
                return (
                  <div key={m.version_id} className={`rounded-xl p-3 border ${isActive ? "border-emerald-400/40" : isShadow ? "border-blue-400/40" : "border-white/10"}`}>
                    <div className="flex items-center justify-between">
                      <div className="font-semibold">{m.model_type}</div>
                      <div className="text-xs opacity-60">{m.version_id}</div>
                    </div>
                    <div className="flex items-center gap-4 mt-2">
                      <Stat label="Avg latency" value={`${(latency?.avg_ms ?? 0).toFixed(1)}ms`} />
                      <Stat label="P95 latency" value={`${(latency?.p95_ms ?? 0).toFixed(1)}ms`} />
                      <div className="text-xs">{isActive ? "active" : isShadow ? "shadow" : ""}</div>
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
          <div className="glass rounded-2xl p-4">
            <div className="font-semibold mb-3">Switch model</div>
            <ModelSwitcher models={models} onChanged={setModels} />
          </div>
        </aside>
      </div>
    </div>
  );
}

function ModelSwitcher({ models, onChanged }: { models: ModelsResponse | null, onChanged: (m: ModelsResponse) => void }) {
  const [active, setActive] = useState<string>("");
  const [shadow, setShadow] = useState<string>("");
  useEffect(() => {
    if (models) {
      setActive(models.active || "");
      setShadow(models.shadow || "");
    }
  }, [models]);
  const submit = async () => {
    await axios.post(`${API}/switch-model`, { active_version: active, shadow_version: shadow || null });
    const res = await axios.get(`${API}/models`);
    onChanged(res.data);
  };
  return (
    <div className="space-y-2 text-sm">
      <select className="w-full rounded-md bg-white/5 p-2" value={active} onChange={e => setActive(e.target.value)}>
        <option value="">select active</option>
        {models?.models.map(m => <option key={m.version_id} value={m.version_id}>{m.version_id}</option>)}
      </select>
      <select className="w-full rounded-md bg-white/5 p-2" value={shadow} onChange={e => setShadow(e.target.value)}>
        <option value="">select shadow</option>
        {models?.models.map(m => <option key={m.version_id} value={m.version_id}>{m.version_id}</option>)}
      </select>
      <button onClick={submit} className="w-full rounded-md bg-white/10 hover:bg-white/20 transition p-2">Switch</button>
    </div>
  );
}

