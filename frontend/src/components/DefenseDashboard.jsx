import { useState, useEffect, useRef } from 'react';
import { Shield, Radar, Award, Layers, Activity, AlertTriangle, CheckCircle } from 'lucide-react';
import { activateDefense } from '../services/api';

function AnimatedNumber({ value, decimals = 1, suffix = '' }) {
  const [display, setDisplay] = useState(0);
  const animRef = useRef(null);
  const startRef = useRef(0);
  const startTimeRef = useRef(null);

  useEffect(() => {
    const from = startRef.current;
    const to = value;
    const duration = 800;

    if (animRef.current) cancelAnimationFrame(animRef.current);
    startTimeRef.current = null;

    const step = (timestamp) => {
      if (!startTimeRef.current) startTimeRef.current = timestamp;
      const elapsed = timestamp - startTimeRef.current;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = from + (to - from) * eased;
      setDisplay(current);
      if (progress < 1) animRef.current = requestAnimationFrame(step);
      else { startRef.current = to; }
    };
    animRef.current = requestAnimationFrame(step);
    return () => cancelAnimationFrame(animRef.current);
  }, [value]);

  return <span>{display.toFixed(decimals)}{suffix}</span>;
}

function RadialGauge({ value, max = 100, color }) {
  const radius = 28, stroke = 6;
  const circumference = 2 * Math.PI * radius;
  const arc = (value / max) * circumference * 0.75;
  const offset = circumference * 0.125;
  return (
    <svg width={72} height={72} viewBox="0 0 72 72">
      <circle cx="36" cy="36" r={radius} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth={stroke}
        strokeDasharray={`${circumference * 0.75} ${circumference}`} strokeDashoffset={-offset}
        strokeLinecap="round" style={{ transform: 'rotate(-225deg)', transformOrigin: '36px 36px' }} />
      <circle cx="36" cy="36" r={radius} fill="none" stroke={color} strokeWidth={stroke}
        strokeDasharray={`${arc} ${circumference}`} strokeDashoffset={-offset}
        strokeLinecap="round"
        style={{
          transform: 'rotate(-225deg)', transformOrigin: '36px 36px',
          transition: 'stroke-dasharray 0.8s cubic-bezier(0.4,0,0.2,1)',
          filter: `drop-shadow(0 0 6px ${color}88)`,
        }} />
      <text x="36" y="38" textAnchor="middle" fill={color} fontSize="12" fontWeight="700" fontFamily="JetBrains Mono">
        {value.toFixed(0)}%
      </text>
    </svg>
  );
}

const DEFENSES = [
  {
    id: 'awmt',
    name: 'AWMT',
    fullName: 'Adversarial World Model Training',
    Icon: Shield,
    color: '#4ECDC4',
    description: 'Min-max robust training against imagined adversarial perturbations',
    overhead: '+23%',
    metric: 'Overhead',
    metricKey: 'overhead',
  },
  {
    id: 'lad',
    name: 'LAD',
    fullName: 'Latent Anomaly Detection',
    Icon: Radar,
    color: '#6C63FF',
    description: 'Normalizing flow anomaly detection on latent state distributions',
    overhead: '91%',
    metric: 'Detection Rate',
    metricKey: 'detectionRate',
  },
  {
    id: 'certified',
    name: 'Certified Robustness',
    fullName: 'Randomized Smoothing',
    Icon: Award,
    color: '#FFD166',
    description: 'Randomized smoothing with L₂ certified radius guarantees',
    overhead: 'R=0.41',
    metric: 'Certified Radius',
    metricKey: 'certifiedRadius',
  },
  {
    id: 'ensemble',
    name: 'Ensemble Defense',
    fullName: 'K Diverse World Models',
    Icon: Layers,
    color: '#FB923C',
    description: 'K diverse world models with disagreement-based anomaly scoring',
    overhead: '0.12',
    metric: 'Disagreement',
    metricKey: 'disagreement',
  },
];

export default function DefenseDashboard({ defenseActive, setDefenseActive, attackActive, metrics }) {
  const [defenseMetrics, setDefenseMetrics] = useState({
    awmt: { detectionRate: 0, overhead: 23, certified: 0.41 },
    lad:  { detectionRate: 0, overhead: 8, certified: 0 },
    certified: { detectionRate: 0, overhead: 15, certified: 0.41 },
    ensemble: { detectionRate: 0, overhead: 18, certified: 0 },
  });

  const [blocked, setBlocked] = useState(false);
  const [defenseScore, setDefenseScore] = useState(0);

  useEffect(() => {
    const activeCount = Object.values(defenseActive).filter(Boolean).length;

    // Compute defenseScore from real defenseMetrics (avg detection rate scaled to 100)
    if (activeCount > 0) {
      const activeDefenseIds = DEFENSES.filter(d => defenseActive[d.id]).map(d => d.id);
      const totalDetection = activeDefenseIds.reduce((sum, id) => sum + (defenseMetrics[id]?.detectionRate || 0), 0);
      const avgDetection = totalDetection / activeDefenseIds.length;
      // Removed backend metrics fallback here to avoid the 99% bug when transitions occur
      const score = avgDetection > 0 ? avgDetection : 0;
      setDefenseScore(Math.min(100, score));
    } else {
      setDefenseScore(0);
    }

    setBlocked(attackActive && activeCount >= 2);

    // When a defense is toggled off, zero out its detectionRate
    setDefenseMetrics(prev => {
      const next = { ...prev };
      DEFENSES.forEach(d => {
        if (!defenseActive[d.id]) {
          next[d.id] = { ...prev[d.id], detectionRate: 0 };
        }
      });
      return next;
    });
  }, [defenseActive, attackActive]); // Note: intentionally omitting defenseMetrics to avoid infinite loop

  const toggleDefense = async (id) => {
    const isActive = !defenseActive[id];
    setDefenseActive(prev => ({ ...prev, [id]: isActive }));
    
    try {
      // Send the actual toggle state (isActive) to the backend
      const response = await activateDefense(id, isActive);
      
      if (isActive) {
        const m = response?.metrics || {};
        const cm = response?.combined_metrics || {};
        // Use individual metrics if available, fall back to combined metrics
        const dr = m.detection_rate ?? cm.detection_rate ?? 0;
        const oh = m.overhead ?? cm.overhead ?? 1.0;
        const cr = m.certified_radius ?? cm.certified_radius ?? 0;
        // Normalize: if detection_rate > 1, it's a percentage (convert to 0-1 first)
        const drNorm = dr > 1 ? dr / 100.0 : dr;
        setDefenseMetrics(prev => ({
          ...prev,
          [id]: {
            detectionRate: drNorm * 100, // store as percentage for display
            overhead: oh,
            certified: cr,
          }
        }));
      }
    } catch (e) {
      console.error("Failed to toggle defense", e);
    }
  };

  const activeCount = Object.values(defenseActive).filter(Boolean).length;

  return (
    <div style={{
      background: 'var(--glass-bg)',
      border: activeCount > 0 ? '1px solid rgba(78,205,196,0.3)' : '1px solid var(--glass-border)',
      borderRadius: 'var(--radius-lg)',
      padding: '24px',
      boxShadow: activeCount > 0 ? 'var(--shadow-card), 0 0 30px rgba(78,205,196,0.12)' : 'var(--shadow-card)',
      transition: 'all 0.4s ease',
    }}>
      {/* Header */}
      <div className="flex items-center justify-between" style={{ marginBottom: 20 }}>
        <div>
          <h3 style={{ fontSize: 15, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 2 }}>
            Defense Dashboard
          </h3>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            {activeCount} of {DEFENSES.length} defenses active
          </div>
        </div>

        {/* Defense Score Composite */}
        <div style={{ textAlign: 'center' }}>
          <div style={{
            fontFamily: 'var(--font-mono)', fontSize: 22, fontWeight: 800,
            color: defenseScore > 70 ? 'var(--color-accent-defense)' : defenseScore > 40 ? 'var(--color-warning)' : 'var(--color-accent-attack)',
            lineHeight: 1,
          }}>
            <AnimatedNumber value={defenseScore} decimals={0} />
          </div>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', fontWeight: 600, letterSpacing: '0.08em', textTransform: 'uppercase', marginTop: 2 }}>
            Defense Score
          </div>
        </div>
      </div>

      {/* Attack Blocked Banner */}
      {blocked && (
        <div style={{
          background: 'rgba(78,205,196,0.1)',
          border: '1px solid rgba(78,205,196,0.35)',
          borderRadius: 'var(--radius-md)',
          padding: '10px 16px',
          marginBottom: 16,
          display: 'flex', alignItems: 'center', gap: 10,
          animation: 'float-up 0.3s ease',
        }}>
          <CheckCircle size={16} color="var(--color-accent-defense)" />
          <div>
            <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--color-accent-defense)' }}>
              Attack Being Blocked ✓
            </div>
            <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
              Multi-layer defense intercepting adversarial perturbations · DR = {(metrics?.detectionRate || 91).toFixed(1)}%
            </div>
          </div>
        </div>
      )}

      {/* Attack Active Warning (no defense) */}
      {attackActive && activeCount === 0 && (
        <div style={{
          background: 'rgba(255,107,107,0.08)',
          border: '1px solid rgba(255,107,107,0.25)',
          borderRadius: 'var(--radius-md)',
          padding: '10px 16px',
          marginBottom: 16,
          display: 'flex', alignItems: 'center', gap: 10,
        }}>
          <AlertTriangle size={16} color="var(--color-accent-attack)" />
          <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            <span style={{ color: 'var(--color-accent-attack)', fontWeight: 700 }}>Warning: </span>
            Attack active with no defenses — enable defenses to reduce ASR
          </div>
        </div>
      )}

      {/* Defense Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
        {DEFENSES.map(({ id, name, fullName, Icon, color, description, overhead, metric }) => {
          const active = defenseActive[id];
          const dm = defenseMetrics[id];
          return (
            <div
              key={id}
              onClick={() => toggleDefense(id)}
              style={{
                background: active ? `${color}10` : 'rgba(255,255,255,0.02)',
                border: `1px solid ${active ? color + '44' : 'var(--glass-border)'}`,
                borderRadius: 'var(--radius-md)',
                padding: '16px',
                cursor: 'pointer',
                transition: 'all 0.3s ease',
                boxShadow: active ? `0 0 20px ${color}22` : 'none',
                position: 'relative',
                overflow: 'hidden',
              }}
            >
              {/* Active glow bar */}
              {active && (
                <div style={{
                  position: 'absolute', top: 0, left: 0, right: 0, height: 2,
                  background: `linear-gradient(to right, transparent, ${color}, transparent)`,
                }} />
              )}

              {/* Top row */}
              <div className="flex items-center justify-between" style={{ marginBottom: 10 }}>
                <div className="flex items-center gap-2">
                  <div style={{
                    width: 30, height: 30, borderRadius: 8,
                    background: active ? `${color}22` : 'rgba(255,255,255,0.05)',
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    border: `1px solid ${active ? color + '44' : 'var(--glass-border)'}`,
                    transition: 'all 0.3s ease',
                  }}>
                    <Icon size={15} color={active ? color : 'var(--text-muted)'} />
                  </div>
                  <div>
                    <div style={{ fontSize: 12, fontWeight: 700, color: active ? color : 'var(--text-primary)' }}>
                      {name}
                    </div>
                  </div>
                </div>
                <label className="toggle-switch" onClick={e => e.stopPropagation()}>
                  <input type="checkbox" checked={active} onChange={() => toggleDefense(id)} />
                  <span className="toggle-track" style={active ? {
                    background: `${color}30`,
                    borderColor: color,
                    boxShadow: `0 0 10px ${color}44`,
                  } : {}} />
                </label>
              </div>

              {/* Description */}
              <div style={{ fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.5, marginBottom: 12 }}>
                {description}
              </div>

              {/* Metric */}
              <div className="flex items-center justify-between">
                <span style={{ fontSize: 10, color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  {metric}
                </span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  {id === 'lad' && (
                    <div style={{ width: 44, height: 8, background: 'rgba(255,255,255,0.08)', borderRadius: 99, overflow: 'hidden' }}>
                      <div style={{
                        height: '100%', borderRadius: 99,
                        width: `${active ? dm.detectionRate : 0}%`,
                        background: color,
                        boxShadow: `0 0 6px ${color}`,
                        transition: 'width 0.8s cubic-bezier(0.4,0,0.2,1)',
                      }} />
                    </div>
                  )}
                  <span style={{
                    fontFamily: 'var(--font-mono)', fontSize: 12, fontWeight: 700,
                    color: active ? color : 'var(--text-muted)',
                    transition: 'color 0.3s ease',
                  }}>
                    {id === 'lad' ? (active ? <AnimatedNumber value={dm.detectionRate} decimals={1} suffix="%" /> : '0.0%')
                      : id === 'certified' ? (active ? 'R=0.41' : 'R=0.00')
                      : id === 'ensemble' ? (active ? '0.12' : '—')
                      : overhead}
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Overall Stats Row */}
      <div style={{
        display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10, marginTop: 16,
        padding: '14px', background: 'rgba(255,255,255,0.02)',
        border: '1px solid var(--glass-border)', borderRadius: 'var(--radius-md)',
      }}>
        {[
          { label: 'Detection Rate', value: activeCount > 0 ? (metrics?.detectionRate || 0) : 0, suffix: '%', color: 'var(--color-accent-defense)' },
          { label: 'False Positives', value: activeCount > 0 ? (metrics?.falsePositiveRate || 0) : 0, suffix: '%', color: 'var(--color-warning)' },
          { label: 'Avg Overhead', value: activeCount > 0 ? (metrics?.defenseOverhead || 1.0) : 1.0, suffix: '×', color: 'var(--text-secondary)', decimals: 2 },
        ].map(({ label, value, suffix, color, decimals = 1 }) => (
          <div key={label} style={{ textAlign: 'center' }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 18, fontWeight: 800, color }}>
              <AnimatedNumber value={value} decimals={decimals} suffix={suffix} />
            </div>
            <div style={{ fontSize: 10, color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.06em', marginTop: 3 }}>
              {label}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
