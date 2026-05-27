import { useState, useEffect } from 'react';
import {
  Activity, Eye, Database, Layers, ChevronRight,
  Shield, Zap, AlertTriangle, RefreshCw, CheckCircle,
} from 'lucide-react';
import useSSE from './hooks/useSSE.js';
import LatentSpaceVisualizer from './components/LatentSpaceVisualizer.jsx';
import AttackControlPanel from './components/AttackControlPanel.jsx';
import DefenseDashboard from './components/DefenseDashboard.jsx';
import PerformanceTimeline from './components/PerformanceTimeline.jsx';
import StealthinessMeter from './components/StealthinessMeter.jsx';
import ResearchMetricsTable from './components/ResearchMetricsTable.jsx';

// ── Navigation items ──────────────────────────────────────────────────────────
const NAV_ITEMS = [
  { id: 'dashboard',    label: 'Dashboard',     Icon: Activity },
  { id: 'latent',      label: 'Latent Space',  Icon: Eye },
  { id: 'experiments', label: 'Experiments',   Icon: Database },
  { id: 'research',    label: 'Research',      Icon: Layers },
];

// ── Stat Card ─────────────────────────────────────────────────────────────────
function StatCard({ label, value, suffix = '', color, subtext }) {
  return (
    <div style={{
      background: 'var(--glass-bg)',
      border: '1px solid var(--glass-border)',
      borderRadius: 'var(--radius-md)',
      padding: '16px 20px',
      flex: 1, minWidth: 130,
    }}>
      <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: 6 }}>
        {label}
      </div>
      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 26, fontWeight: 800, color: color || 'var(--text-primary)', lineHeight: 1 }}>
        {typeof value === 'number' ? value.toFixed(value < 1 ? 3 : 1) : value}{suffix}
      </div>
      {subtext && <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 4 }}>{subtext}</div>}
    </div>
  );
}

// ── Placeholder views ─────────────────────────────────────────────────────────
function PlaceholderView({ title, description, icon: Icon }) {
  return (
    <div style={{
      display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
      minHeight: 400, gap: 16, color: 'var(--text-muted)',
    }}>
      <div style={{ width: 64, height: 64, borderRadius: 16, background: 'var(--glass-bg)', border: '1px solid var(--glass-border)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <Icon size={28} color="var(--color-primary)" />
      </div>
      <div style={{ textAlign: 'center' }}>
        <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 6 }}>{title}</div>
        <div style={{ fontSize: 13, color: 'var(--text-muted)', maxWidth: 400 }}>{description}</div>
      </div>
      <div style={{ padding: '6px 16px', background: 'var(--color-primary-dim)', border: '1px solid rgba(108,99,255,0.3)', borderRadius: 99, fontSize: 11, color: 'var(--color-primary)', fontWeight: 600 }}>
        Coming in full implementation
      </div>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
export default function App() {
  const [activeView, setActiveView] = useState('dashboard');
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // Core state
  const [attackActive, setAttackActive]       = useState(false);
  const [currentAttack, setCurrentAttack]     = useState('GLA');
  const [attackBudget, setAttackBudget]       = useState(0.05);
  const [currentEnvironment, setCurrentEnvironment] = useState('Cheetah-run');
  const [defenseActive, setDefenseActive]     = useState({
    awmt: false, lad: false, certified: false, ensemble: false,
  });

  // SSE hook for live metrics
  const { metrics, connected } = useSSE({ attackActive, defenseActive });

  const anyDefense = Object.values(defenseActive).some(Boolean);
  const defenseCount = Object.values(defenseActive).filter(Boolean).length;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh', background: 'var(--bg-primary)' }}>
      {/* ── NAVBAR ── */}
      <nav style={{
        height: 60, display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        padding: '0 24px',
        background: 'rgba(10,10,15,0.85)',
        backdropFilter: 'blur(20px)',
        borderBottom: '1px solid var(--glass-border)',
        position: 'sticky', top: 0, zIndex: 100,
        boxShadow: '0 4px 24px rgba(0,0,0,0.3)',
      }}>
        {/* Logo */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div style={{
            width: 36, height: 36, borderRadius: 10,
            background: 'linear-gradient(135deg, rgba(108,99,255,0.3), rgba(255,107,107,0.2))',
            border: '1px solid rgba(108,99,255,0.4)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 18,
            boxShadow: '0 0 16px rgba(108,99,255,0.3)',
          }}>⚔️</div>
          <div>
            <div style={{ fontSize: 14, fontWeight: 800, color: 'var(--text-primary)', letterSpacing: '-0.01em', lineHeight: 1.2 }}>
              AdvWM
            </div>
            <div style={{ fontSize: 10, color: 'var(--text-muted)', fontWeight: 600, letterSpacing: '0.06em' }}>
              DASHBOARD
            </div>
          </div>
          <div style={{ width: 1, height: 28, background: 'var(--glass-border)', margin: '0 8px' }} />
          <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', gap: 6 }}>
            Adversarial World Model Security
            <span style={{ fontSize: 10, color: 'var(--text-muted)', fontWeight: 500 }}>v1.0</span>
          </div>
        </div>

        {/* Center status */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          {/* Attack status */}
          <div style={{
            display: 'flex', alignItems: 'center', gap: 8,
            padding: '6px 14px', borderRadius: 99,
            background: attackActive ? 'rgba(255,107,107,0.12)' : 'rgba(255,255,255,0.04)',
            border: `1px solid ${attackActive ? 'rgba(255,107,107,0.35)' : 'var(--glass-border)'}`,
            fontSize: 11, fontWeight: 700, letterSpacing: '0.06em',
            color: attackActive ? 'var(--color-accent-attack)' : 'var(--text-muted)',
            transition: 'all 0.4s ease',
          }}>
            {attackActive && <span className="live-dot" style={{ width: 6, height: 6 }} />}
            <Zap size={11} />
            {attackActive ? `${currentAttack} ACTIVE` : 'NO ATTACK'}
          </div>

          {/* Defense status */}
          {anyDefense && (
            <div style={{
              display: 'flex', alignItems: 'center', gap: 7,
              padding: '6px 14px', borderRadius: 99,
              background: 'rgba(78,205,196,0.12)',
              border: '1px solid rgba(78,205,196,0.35)',
              fontSize: 11, fontWeight: 700, letterSpacing: '0.06em',
              color: 'var(--color-accent-defense)',
            }}>
              <Shield size={11} />
              {defenseCount} DEFENSE{defenseCount > 1 ? 'S' : ''} ACTIVE
            </div>
          )}

          {/* Environment chip */}
          <div style={{
            padding: '6px 12px', borderRadius: 99,
            background: 'rgba(108,99,255,0.08)',
            border: '1px solid rgba(108,99,255,0.2)',
            fontSize: 11, fontWeight: 600, color: 'var(--color-primary)',
          }}>
            {currentEnvironment}
          </div>
        </div>

        {/* Right side */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{
            display: 'flex', alignItems: 'center', gap: 6,
            fontSize: 11, color: connected ? 'var(--color-success)' : 'var(--text-muted)',
          }}>
            <div style={{
              width: 6, height: 6, borderRadius: 50,
              background: connected ? 'var(--color-success)' : 'var(--text-muted)',
            }} />
            {connected ? 'Connected' : 'Demo Mode'}
          </div>
          <div style={{
            fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-muted)',
            padding: '4px 10px', background: 'rgba(255,255,255,0.04)',
            border: '1px solid var(--glass-border)', borderRadius: 'var(--radius-sm)',
          }}>
            ε = {attackBudget.toFixed(3)}
          </div>
        </div>
      </nav>

      {/* ── BODY ── */}
      <div style={{ display: 'flex', flex: 1, overflow: 'hidden' }}>
        {/* ── SIDEBAR ── */}
        <aside style={{
          width: sidebarOpen ? 220 : 60,
          transition: 'width 0.3s cubic-bezier(0.4,0,0.2,1)',
          background: 'rgba(10,10,15,0.7)',
          backdropFilter: 'blur(16px)',
          borderRight: '1px solid var(--glass-border)',
          display: 'flex', flexDirection: 'column',
          padding: '16px 0',
          flexShrink: 0,
          zIndex: 50,
        }}>
          {/* Toggle */}
          <button
            onClick={() => setSidebarOpen(p => !p)}
            style={{
              background: 'none', border: 'none', cursor: 'pointer',
              padding: '6px 16px', marginBottom: 8, textAlign: 'right',
              color: 'var(--text-muted)',
            }}
          >
            <ChevronRight size={16} style={{ transform: sidebarOpen ? 'rotate(180deg)' : 'none', transition: 'transform 0.3s ease' }} />
          </button>

          {NAV_ITEMS.map(({ id, label, Icon }) => (
            <button
              key={id}
              onClick={() => setActiveView(id)}
              style={{
                display: 'flex', alignItems: 'center', gap: 12,
                padding: '12px 20px',
                background: activeView === id ? 'rgba(108,99,255,0.12)' : 'transparent',
                border: 'none',
                borderLeft: `3px solid ${activeView === id ? 'var(--color-primary)' : 'transparent'}`,
                cursor: 'pointer',
                transition: 'all 0.2s ease',
                color: activeView === id ? 'var(--color-primary)' : 'var(--text-secondary)',
                width: '100%',
                textAlign: 'left',
                overflow: 'hidden',
                whiteSpace: 'nowrap',
              }}
            >
              <Icon size={18} style={{ flexShrink: 0 }} />
              {sidebarOpen && (
                <span style={{ fontSize: 13, fontWeight: activeView === id ? 700 : 500, letterSpacing: '0.01em' }}>
                  {label}
                </span>
              )}
            </button>
          ))}

          {/* Sidebar bottom info */}
          {sidebarOpen && (
            <div style={{ marginTop: 'auto', padding: '16px 20px' }}>
              <div style={{ fontSize: 10, color: 'var(--text-muted)', lineHeight: 1.6 }}>
                <div style={{ fontWeight: 700, color: 'var(--text-secondary)', marginBottom: 4 }}>Research Mode</div>
                <div>Imagination Poisoning</div>
                <div>NeurIPS 2024</div>
              </div>
            </div>
          )}
        </aside>

        {/* ── MAIN CONTENT ── */}
        <main style={{ flex: 1, overflowY: 'auto', position: 'relative' }}>
          {activeView === 'dashboard' && (
            <>
              {/* Quick Stats Bar */}
              <div style={{ display: 'flex', gap: 12, padding: '20px 20px 0', flexWrap: 'wrap' }}>
                <StatCard
                  label="Attack Success Rate"
                  value={attackActive ? (metrics?.attackSuccessRate ?? 0) : 0}
                  suffix="%"
                  color={attackActive ? 'var(--color-accent-attack)' : 'var(--text-muted)'}
                  subtext={attackActive ? `${currentAttack} · ε=${attackBudget.toFixed(3)}` : 'No attack running'}
                />
                <StatCard
                  label="KL Divergence"
                  value={attackActive ? (metrics?.stealthinessScore ?? 0) : 0}
                  color={attackActive && (metrics?.stealthinessScore ?? 0) < 0.05 ? 'var(--color-success)' : 'var(--color-warning)'}
                  subtext={attackActive ? ((metrics?.stealthinessScore ?? 0) < 0.05 ? 'Stealthy ✓' : 'Detectable ⚠') : 'Baseline'}
                />
                <StatCard
                  label="Detection Rate"
                  value={anyDefense ? (metrics?.detectionRate ?? 0) : 0}
                  suffix="%"
                  color={anyDefense ? 'var(--color-accent-defense)' : 'var(--text-muted)'}
                  subtext={anyDefense ? `${defenseCount} defense layer${defenseCount > 1 ? 's' : ''}` : 'No defense active'}
                />
                <StatCard
                  label="Policy Degradation"
                  value={attackActive ? (metrics?.policyDegradation ?? 0) : 0}
                  suffix="%"
                  color={attackActive ? 'var(--color-accent-attack)' : 'var(--text-muted)'}
                  subtext="Δ cumulative reward"
                />
                <StatCard
                  label="Certified Radius"
                  value={metrics?.certifiedRadius ?? 0}
                  color="var(--color-accent-clean)"
                  subtext="L₂ bound · randomized smoothing"
                />
              </div>

              {/* Main Dashboard Grid */}
              <div className="dashboard-grid">
                {/* Row 1: Latent Space (8) + Stealthiness (4) */}
                <div className="col-span-8">
                  <LatentSpaceVisualizer
                    attackActive={attackActive}
                    currentAttack={currentAttack}
                    currentEnvironment={currentEnvironment}
                  />
                </div>
                <div className="col-span-4">
                  <StealthinessMeter
                    attackActive={attackActive}
                    metrics={metrics}
                  />
                </div>

                {/* Row 2: Attack Panel (5) + Defense (7) */}
                <div className="col-span-5">
                  <AttackControlPanel
                    attackActive={attackActive}
                    setAttackActive={setAttackActive}
                    currentAttack={currentAttack}
                    setCurrentAttack={setCurrentAttack}
                    attackBudget={attackBudget}
                    setAttackBudget={setAttackBudget}
                    currentEnvironment={currentEnvironment}
                    setCurrentEnvironment={setCurrentEnvironment}
                  />
                </div>
                <div className="col-span-7">
                  <DefenseDashboard
                    defenseActive={defenseActive}
                    setDefenseActive={setDefenseActive}
                    attackActive={attackActive}
                    metrics={metrics}
                  />
                </div>

                {/* Row 3: Performance Timeline (12) */}
                <div className="col-span-12">
                  <PerformanceTimeline
                    attackActive={attackActive}
                    defenseActive={defenseActive}
                  />
                </div>

                {/* Row 4: Research Metrics (12) */}
                <div className="col-span-12">
                  <ResearchMetricsTable
                    metrics={metrics}
                    attackActive={attackActive}
                    defenseActive={defenseActive}
                  />
                </div>
              </div>
            </>
          )}

          {activeView === 'latent' && (
            <div style={{ padding: 20 }}>
              <div style={{ marginBottom: 20 }}>
                <h2 style={{ fontSize: 22, fontWeight: 800, color: 'var(--text-primary)', marginBottom: 4 }}>Latent Space Analysis</h2>
                <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>Detailed t-SNE visualization of world model latent states</div>
              </div>
              <LatentSpaceVisualizer
                attackActive={attackActive}
                currentAttack={currentAttack}
                currentEnvironment={currentEnvironment}
              />
              <div style={{ marginTop: 20 }}>
                <PerformanceTimeline attackActive={attackActive} defenseActive={defenseActive} />
              </div>
            </div>
          )}

          {activeView === 'experiments' && (
            <div style={{ padding: 20 }}>
              <div style={{ marginBottom: 20 }}>
                <h2 style={{ fontSize: 22, fontWeight: 800, color: 'var(--text-primary)', marginBottom: 4 }}>Experiments</h2>
                <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>Run and track adversarial attack experiments</div>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20 }}>
                <AttackControlPanel
                  attackActive={attackActive}
                  setAttackActive={setAttackActive}
                  currentAttack={currentAttack}
                  setCurrentAttack={setCurrentAttack}
                  attackBudget={attackBudget}
                  setAttackBudget={setAttackBudget}
                  currentEnvironment={currentEnvironment}
                  setCurrentEnvironment={setCurrentEnvironment}
                />
                <ResearchMetricsTable
                  metrics={metrics}
                  attackActive={attackActive}
                  defenseActive={defenseActive}
                />
              </div>
            </div>
          )}

          {activeView === 'research' && (
            <div style={{ padding: 20 }}>
              <div style={{ marginBottom: 20 }}>
                <h2 style={{ fontSize: 22, fontWeight: 800, color: 'var(--text-primary)', marginBottom: 4 }}>Research Overview</h2>
                <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>Publication-quality metrics and figures</div>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20, marginBottom: 20 }}>
                <StealthinessMeter attackActive={attackActive} metrics={metrics} />
                <DefenseDashboard
                  defenseActive={defenseActive}
                  setDefenseActive={setDefenseActive}
                  attackActive={attackActive}
                  metrics={metrics}
                />
              </div>
              <ResearchMetricsTable
                metrics={metrics}
                attackActive={attackActive}
                defenseActive={defenseActive}
              />
            </div>
          )}
        </main>
      </div>

      {/* ── FOOTER ── */}
      <footer style={{
        padding: '10px 24px',
        background: 'rgba(10,10,15,0.7)',
        borderTop: '1px solid var(--glass-border)',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        fontSize: 11, color: 'var(--text-muted)',
        backdropFilter: 'blur(16px)',
      }}>
        <span>Adversarial World Model Security · NeurIPS 2024 Research Dashboard · Real-time Mode</span>
        <span>React + D3.js · {new Date().getFullYear()}</span>
      </footer>
    </div>
  );
}
