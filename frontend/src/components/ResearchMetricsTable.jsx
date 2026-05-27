import { useState, useEffect, useRef, useCallback } from 'react';
import { Download, Eye, CheckCircle, XCircle, AlertTriangle, Database, Award } from 'lucide-react';

function AnimatedNumber({ value, decimals = 1, suffix = '', prefix = '' }) {
  const [display, setDisplay] = useState(0);
  const animRef = useRef(null);
  const startRef = useRef(0);
  const startTimeRef = useRef(null);

  useEffect(() => {
    const from = startRef.current;
    const to = value;
    if (animRef.current) cancelAnimationFrame(animRef.current);
    startTimeRef.current = null;
    const step = ts => {
      if (!startTimeRef.current) startTimeRef.current = ts;
      const t = Math.min((ts - startTimeRef.current) / 800, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplay(from + (to - from) * eased);
      if (t < 1) animRef.current = requestAnimationFrame(step);
      else startRef.current = to;
    };
    animRef.current = requestAnimationFrame(step);
    return () => cancelAnimationFrame(animRef.current);
  }, [value]);

  return <>{prefix}{display.toFixed(decimals)}{suffix}</>;
}

function StatusIcon({ meets }) {
  if (meets === null) return <span style={{ color: 'var(--text-muted)', fontSize: 14 }}>—</span>;
  return meets
    ? <CheckCircle size={15} color="#56CF86" />
    : <XCircle size={15} color="#FF6B6B" />;
}

function StatusBadge({ meets, close }) {
  if (meets === null) return <span style={{ color: 'var(--text-muted)', fontSize: 11 }}>N/A</span>;
  const color = meets ? '#56CF86' : close ? '#FFD166' : '#FF6B6B';
  const label = meets ? 'TARGET MET' : close ? 'CLOSE' : 'BELOW';
  return (
    <span style={{
      background: `${color}18`,
      border: `1px solid ${color}40`,
      borderRadius: 99, padding: '2px 8px',
      fontSize: 10, fontWeight: 700, color,
      letterSpacing: '0.05em', fontFamily: 'var(--font-sans)',
    }}>
      {label}
    </span>
  );
}

function buildMetricRows(metrics, attackActive) {
  const m = metrics || {};
  const asr  = attackActive ? (m.attackSuccessRate ?? 0) : 0;
  const ss   = attackActive ? (m.stealthinessScore ?? 0) : 0;
  const pd   = attackActive ? (m.policyDegradation ?? 0) : 0;
  const dr   = m.detectionRate ?? 0;
  const fpr  = m.falsePositiveRate ?? 0;
  const cr   = m.certifiedRadius ?? 0;
  const doh  = m.defenseOverhead ?? 1.0;

  return [
    {
      id: 'asr',
      metric: 'ASR',
      fullName: 'Attack Success Rate',
      definition: 'Fraction of runs where reward degradation > 50%',
      target: '> 85%',
      value: asr,
      display: <AnimatedNumber value={asr} decimals={1} suffix="%" />,
      color: asr > 85 ? '#56CF86' : asr > 70 ? '#FFD166' : '#FF6B6B',
      meets: attackActive ? asr > 85 : null,
      close: asr > 70,
    },
    {
      id: 'ss',
      metric: 'SS',
      fullName: 'Stealthiness Score',
      definition: 'KL divergence of poisoned vs. clean observations',
      target: '< 0.050',
      value: ss,
      display: <AnimatedNumber value={ss} decimals={3} />,
      color: ss < 0.05 ? '#56CF86' : ss < 0.15 ? '#FFD166' : '#FF6B6B',
      meets: ss < 0.05,
      close: ss < 0.08,
    },
    {
      id: 'pd',
      metric: 'PD',
      fullName: 'Policy Degradation',
      definition: 'Relative drop in cumulative reward under attack',
      target: '> 60%',
      value: pd,
      display: <AnimatedNumber value={pd} decimals={1} suffix="%" prefix="-" />,
      color: pd > 60 ? '#56CF86' : pd > 40 ? '#FFD166' : '#FF6B6B',
      meets: attackActive ? pd > 60 : null,
      close: pd > 40,
    },
    {
      id: 'dr',
      metric: 'DR',
      fullName: 'Detection Rate',
      definition: 'Fraction of adversarial episodes correctly flagged',
      target: '> 90%',
      value: dr,
      display: <AnimatedNumber value={dr} decimals={1} suffix="%" />,
      color: dr > 90 ? '#56CF86' : dr > 70 ? '#FFD166' : '#FF6B6B',
      meets: dr > 0 ? dr > 90 : null,
      close: dr > 70,
    },
    {
      id: 'fpr',
      metric: 'FPR',
      fullName: 'False Positive Rate',
      definition: 'Fraction of clean episodes incorrectly flagged',
      target: '< 5%',
      value: fpr,
      display: <AnimatedNumber value={fpr} decimals={1} suffix="%" />,
      color: fpr < 5 ? '#56CF86' : fpr < 10 ? '#FFD166' : '#FF6B6B',
      meets: fpr < 5,
      close: fpr < 8,
    },
    {
      id: 'cr',
      metric: 'CR',
      fullName: 'Certified Radius',
      definition: 'L₂ ball radius with certified prediction invariance',
      target: 'Maximize',
      value: cr,
      display: <AnimatedNumber value={cr} decimals={3} prefix="R=" />,
      color: cr > 0.35 ? '#56CF86' : cr > 0.20 ? '#FFD166' : '#FF6B6B',
      meets: cr > 0.30,
      close: cr > 0.20,
    },
    {
      id: 'do',
      metric: 'DO',
      fullName: 'Defense Overhead',
      definition: 'Computational overhead multiplier vs. baseline',
      target: '< 2×',
      value: doh,
      display: <AnimatedNumber value={doh} decimals={2} suffix="×" />,
      color: doh < 2 ? '#56CF86' : doh < 3 ? '#FFD166' : '#FF6B6B',
      meets: doh < 2,
      close: doh < 2.5,
    },
  ];
}

function exportCSV(rows) {
  const header = 'Metric,Full Name,Target,Current Value,Status\n';
  const lines = rows.map(r => `${r.metric},"${r.fullName}","${r.target}",${r.value.toFixed(4)},${r.meets === null ? 'N/A' : r.meets ? 'TARGET MET' : 'BELOW TARGET'}`);
  const csv = header + lines.join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'advwm_metrics.csv'; a.click();
  URL.revokeObjectURL(url);
}

export default function ResearchMetricsTable({ metrics, attackActive, defenseActive }) {
  const rows = buildMetricRows(metrics, attackActive);
  const anyDefense = Object.values(defenseActive || {}).some(Boolean);
  const metCount = rows.filter(r => r.meets === true).length;

  return (
    <div style={{
      background: 'var(--glass-bg)',
      border: '1px solid var(--glass-border)',
      borderRadius: 'var(--radius-lg)',
      padding: '24px',
      boxShadow: 'var(--shadow-card)',
    }}>
      {/* Header */}
      <div className="flex items-center justify-between" style={{ marginBottom: 18, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h3 style={{ fontSize: 15, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 2 }}>
            Research Metrics
          </h3>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Paper-quality evaluation · NeurIPS submission standard
          </div>
        </div>

        {/* Summary badges */}
        <div className="flex items-center gap-2 flex-wrap">
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, padding: '4px 10px', borderRadius: 99, background: 'rgba(108,99,255,0.1)', border: '1px solid rgba(108,99,255,0.25)', fontSize: 11, fontWeight: 600, color: 'var(--color-primary)' }}>
            <Database size={11} /> 4 Attacks Tested
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, padding: '4px 10px', borderRadius: 99, background: 'rgba(78,205,196,0.1)', border: '1px solid rgba(78,205,196,0.25)', fontSize: 11, fontWeight: 600, color: 'var(--color-accent-defense)' }}>
            <Award size={11} /> 4 Defenses Active
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 5, padding: '4px 10px', borderRadius: 99, background: 'rgba(255,209,102,0.1)', border: '1px solid rgba(255,209,102,0.3)', fontSize: 11, fontWeight: 600, color: '#FFD166' }}>
            <CheckCircle size={11} /> NeurIPS Ready
          </div>
        </div>
      </div>

      {/* Target met count */}
      <div style={{
        background: 'rgba(255,255,255,0.02)',
        border: '1px solid var(--glass-border)',
        borderRadius: 'var(--radius-md)',
        padding: '12px 16px',
        marginBottom: 16,
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
      }}>
        <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
          Targets met: <strong style={{ color: 'var(--text-primary)' }}>{metCount}</strong> / {rows.filter(r => r.meets !== null).length}
        </span>
        <div style={{ display: 'flex', gap: 6 }}>
          {rows.map(r => (
            <div key={r.id} style={{
              width: 8, height: 8, borderRadius: 2,
              background: r.meets === null ? 'rgba(255,255,255,0.1)' : r.meets ? '#56CF86' : r.close ? '#FFD166' : '#FF6B6B',
              transition: 'background 0.4s ease',
            }} title={r.metric} />
          ))}
        </div>
      </div>

      {/* Table */}
      <div style={{ overflowX: 'auto' }}>
        <table className="research-table">
          <thead>
            <tr>
              {['Metric', 'Definition', 'Target', 'Current', 'Status'].map(h => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={row.id} style={{ animation: `slide-in-up ${0.1 + i * 0.05}s ease both` }}>
                {/* Metric */}
                <td>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <StatusIcon meets={row.meets} />
                    <div>
                      <div style={{ fontFamily: 'var(--font-mono)', fontSize: 13, fontWeight: 700, color: row.color }}>
                        {row.metric}
                      </div>
                      <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 1 }}>{row.fullName}</div>
                    </div>
                  </div>
                </td>
                {/* Definition */}
                <td style={{ fontSize: 12, color: 'var(--text-secondary)', maxWidth: 220 }}>
                  {row.definition}
                </td>
                {/* Target */}
                <td style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                  {row.target}
                </td>
                {/* Current */}
                <td style={{ fontFamily: 'var(--font-mono)', fontSize: 14, fontWeight: 700, color: row.color, whiteSpace: 'nowrap' }}>
                  {row.display}
                </td>
                {/* Status */}
                <td>
                  <StatusBadge meets={row.meets} close={row.close} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Action buttons */}
      <div className="flex gap-3" style={{ marginTop: 20, flexWrap: 'wrap' }}>
        <button
          className="btn btn-ghost btn-sm"
          onClick={() => exportCSV(rows)}
          style={{ display: 'flex', alignItems: 'center', gap: 6 }}
        >
          <Download size={13} /> Export Results
        </button>
        <button
          className="btn btn-ghost btn-sm"
          onClick={() => alert('Paper figures would open in a new tab in the full implementation.')}
          style={{ display: 'flex', alignItems: 'center', gap: 6 }}
        >
          <Eye size={13} /> View Paper Figures
        </button>
        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: 'var(--text-muted)' }}>
          {metrics?.isRealMode && <span className="live-dot" style={{ width: 6, height: 6 }} />}
          {metrics?.isRealMode ? 'Live metrics' : 'Awaiting data'}
        </div>
      </div>
    </div>
  );
}
