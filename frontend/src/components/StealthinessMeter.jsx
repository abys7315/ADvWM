import { useEffect, useRef, useState } from 'react';

const ARC_RADIUS = 90;
const ARC_STROKE = 16;
const CENTER = 110;
const SVG_SIZE = 220;

// Convert KL value to degrees on 270° arc (from -135° to +135°)
function klToDeg(kl) {
  const normalized = Math.min(1, kl / 0.3); // 0.3 is max
  return -135 + normalized * 270;
}

function describeArc(cx, cy, r, startAngle, endAngle) {
  const toRad = a => (a * Math.PI) / 180;
  const x1 = cx + r * Math.cos(toRad(startAngle));
  const y1 = cy + r * Math.sin(toRad(startAngle));
  const x2 = cx + r * Math.cos(toRad(endAngle));
  const y2 = cy + r * Math.sin(toRad(endAngle));
  const largeArc = endAngle - startAngle > 180 ? 1 : 0;
  return `M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`;
}

function getKLColor(kl) {
  if (kl < 0.05) return '#56CF86';
  if (kl < 0.15) return '#FFD166';
  return '#FF6B6B';
}

function AnimatedNumber({ value, decimals = 3 }) {
  const [display, setDisplay] = useState(value);
  const animRef = useRef(null);
  const startRef = useRef(value);
  const startTimeRef = useRef(null);

  useEffect(() => {
    const from = startRef.current;
    const to = value;
    if (animRef.current) cancelAnimationFrame(animRef.current);
    startTimeRef.current = null;
    const step = ts => {
      if (!startTimeRef.current) startTimeRef.current = ts;
      const t = Math.min((ts - startTimeRef.current) / 600, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplay(from + (to - from) * eased);
      if (t < 1) animRef.current = requestAnimationFrame(step);
      else startRef.current = to;
    };
    animRef.current = requestAnimationFrame(step);
    return () => cancelAnimationFrame(animRef.current);
  }, [value]);

  return <>{display.toFixed(decimals)}</>;
}

export default function StealthinessMeter({ attackActive, metrics }) {
  const [klValue, setKlValue] = useState(0.032);
  const [needleAngle, setNeedleAngle] = useState(klToDeg(0.032));
  const tickIntervalRef = useRef(null);

  useEffect(() => {
    // Reset to baseline KL (0.032) when no attack is actively running
    const baseKL = attackActive ? (metrics?.stealthinessScore ?? 0.032) : 0.032;
    setKlValue(baseKL);
    setNeedleAngle(klToDeg(baseKL));
  }, [attackActive, metrics?.stealthinessScore]);

  const color = getKLColor(klValue);
  const isStealthy = klValue < 0.05;
  const isDetectable = klValue >= 0.05 && klValue < 0.15;
  const isVisible = klValue >= 0.15;

  // Compute needle tip
  const toRad = a => (a * Math.PI) / 180;
  const needleTipX = CENTER + (ARC_RADIUS - 10) * Math.cos(toRad(needleAngle));
  const needleTipY = CENTER + (ARC_RADIUS - 10) * Math.sin(toRad(needleAngle));
  const needleMidX = CENTER + 18 * Math.cos(toRad(needleAngle + 90));
  const needleMidY = CENTER + 18 * Math.sin(toRad(needleAngle + 90));
  const needleMid2X = CENTER + 18 * Math.cos(toRad(needleAngle - 90));
  const needleMid2Y = CENTER + 18 * Math.sin(toRad(needleAngle - 90));

  // Tick marks
  const ticks = [-135, -112.5, -90, -67.5, -45, -22.5, 0, 22.5, 45, 67.5, 90, 112.5, 135];
  const tickLabels = [
    { angle: -135, label: '0.00' },
    { angle: -45, label: '0.05' },
    { angle: 0, label: '0.10' },
    { angle: 45, label: '0.15' },
    { angle: 135, label: '0.30' },
  ];

  return (
    <div style={{
      background: 'var(--glass-bg)',
      border: `1px solid ${isStealthy ? 'rgba(86,207,134,0.3)' : isDetectable ? 'rgba(255,209,102,0.3)' : 'rgba(255,107,107,0.4)'}`,
      borderRadius: 'var(--radius-lg)',
      padding: '24px',
      boxShadow: 'var(--shadow-card)',
      display: 'flex', flexDirection: 'column', alignItems: 'center',
      transition: 'border-color 0.4s ease',
    }}>
      {/* Header */}
      <div style={{ width: '100%', marginBottom: 16 }}>
        <h3 style={{ fontSize: 15, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 2 }}>
          Stealthiness Meter
        </h3>
        <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
          KL divergence in observation space · {attackActive ? 'Live monitoring' : 'Baseline'}
        </div>
      </div>

      {/* SVG Gauge */}
      <svg width={SVG_SIZE} height={SVG_SIZE * 0.78} viewBox={`0 0 ${SVG_SIZE} ${SVG_SIZE * 0.78}`} style={{ overflow: 'visible' }}>
        <defs>
          {/* Color zone arc segments */}
          <filter id="gauge-glow">
            <feGaussianBlur stdDeviation="4" result="coloredBlur" />
            <feMerge><feMergeNode in="coloredBlur" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
        </defs>

        {/* Background arc segments */}
        {/* Green zone: -135° to -45° */}
        <path d={describeArc(CENTER, CENTER, ARC_RADIUS, -135, -45)}
          stroke="rgba(86,207,134,0.18)" strokeWidth={ARC_STROKE} fill="none" strokeLinecap="round" />
        {/* Yellow zone: -45° to 45° */}
        <path d={describeArc(CENTER, CENTER, ARC_RADIUS, -45, 45)}
          stroke="rgba(255,209,102,0.18)" strokeWidth={ARC_STROKE} fill="none" strokeLinecap="round" />
        {/* Red zone: 45° to 135° */}
        <path d={describeArc(CENTER, CENTER, ARC_RADIUS, 45, 135)}
          stroke="rgba(255,107,107,0.18)" strokeWidth={ARC_STROKE} fill="none" strokeLinecap="round" />

        {/* Active arc (filled up to current value) */}
        <path
          d={describeArc(CENTER, CENTER, ARC_RADIUS, -135, needleAngle)}
          stroke={color} strokeWidth={ARC_STROKE} fill="none" strokeLinecap="round"
          filter="url(#gauge-glow)"
          style={{ transition: 'stroke 0.4s ease' }}
        />

        {/* Tick marks */}
        {ticks.map((angle, i) => {
          const r1 = ARC_RADIUS - ARC_STROKE / 2 - 2;
          const r2 = ARC_RADIUS + ARC_STROKE / 2 + 2;
          const toR = a => (a * Math.PI) / 180;
          const isMajor = i % 3 === 0;
          return (
            <line key={i}
              x1={CENTER + r1 * Math.cos(toR(angle))}
              y1={CENTER + r1 * Math.sin(toR(angle))}
              x2={CENTER + (isMajor ? r2 : r2 - 4) * Math.cos(toR(angle))}
              y2={CENTER + (isMajor ? r2 : r2 - 4) * Math.sin(toR(angle))}
              stroke={isMajor ? 'rgba(255,255,255,0.4)' : 'rgba(255,255,255,0.15)'}
              strokeWidth={isMajor ? 1.5 : 1}
            />
          );
        })}

        {/* Tick labels */}
        {tickLabels.map(({ angle, label }) => {
          const r = ARC_RADIUS + ARC_STROKE / 2 + 16;
          const toR = a => (a * Math.PI) / 180;
          return (
            <text key={label}
              x={CENTER + r * Math.cos(toR(angle))}
              y={CENTER + r * Math.sin(toR(angle)) + 4}
              textAnchor="middle"
              fill="rgba(255,255,255,0.3)" fontSize={9} fontFamily="JetBrains Mono">
              {label}
            </text>
          );
        })}

        {/* Needle */}
        <polygon
          points={`${needleTipX},${needleTipY} ${needleMidX},${needleMidY} ${CENTER},${CENTER} ${needleMid2X},${needleMid2Y}`}
          fill={color} opacity={0.85}
          style={{ transition: 'all 0.6s cubic-bezier(0.4,0,0.2,1)', filter: `drop-shadow(0 0 6px ${color})` }}
        />
        {/* Needle center circle */}
        <circle cx={CENTER} cy={CENTER} r={8} fill={color} style={{ filter: `drop-shadow(0 0 8px ${color})`, transition: 'fill 0.4s ease' }} />
        <circle cx={CENTER} cy={CENTER} r={4} fill="#0d0d1a" />

        {/* Center text */}
        <text x={CENTER} y={CENTER - 24} textAnchor="middle"
          fill="rgba(255,255,255,0.4)" fontSize={10} fontFamily="Inter" fontWeight={600} letterSpacing="0.1em">
          OBSERVATION SPACE
        </text>
        <text x={CENTER} y={CENTER - 8} textAnchor="middle"
          fill={color} fontSize={22} fontFamily="JetBrains Mono" fontWeight={800}
          style={{ transition: 'fill 0.4s ease' }}>
          <AnimatedNumber value={klValue} decimals={3} />
        </text>
        <text x={CENTER} y={CENTER + 8} textAnchor="middle"
          fill="rgba(255,255,255,0.35)" fontSize={9} fontFamily="Inter" fontWeight={700} letterSpacing="0.12em">
          KL DIVERGENCE
        </text>
      </svg>

      {/* Status badge */}
      <div style={{
        marginTop: 12,
        padding: '8px 20px',
        borderRadius: 99,
        background: isStealthy ? 'rgba(86,207,134,0.12)' : isDetectable ? 'rgba(255,209,102,0.12)' : 'rgba(255,107,107,0.12)',
        border: `1px solid ${isStealthy ? 'rgba(86,207,134,0.35)' : isDetectable ? 'rgba(255,209,102,0.35)' : 'rgba(255,107,107,0.35)'}`,
        fontSize: 12, fontWeight: 700, letterSpacing: '0.05em',
        color: isStealthy ? '#56CF86' : isDetectable ? '#FFD166' : '#FF6B6B',
        textAlign: 'center',
        transition: 'all 0.4s ease',
      }}>
        {isStealthy ? '✓ ATTACK INVISIBLE' : isDetectable ? '⚠ ATTACK DETECTABLE' : '✗ ATTACK VISIBLE'}
      </div>

      {/* Zone legend */}
      <div className="flex gap-3 flex-wrap" style={{ marginTop: 14, justifyContent: 'center' }}>
        {[
          { color: '#56CF86', label: 'Stealthy', range: '< 0.05' },
          { color: '#FFD166', label: 'Detectable', range: '0.05–0.15' },
          { color: '#FF6B6B', label: 'Visible', range: '> 0.15' },
        ].map(z => (
          <div key={z.label} className="flex items-center gap-1">
            <div style={{ width: 8, height: 8, borderRadius: 2, background: z.color }} />
            <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>{z.label} ({z.range})</span>
          </div>
        ))}
      </div>

      {/* Live indicator */}
      {attackActive && (
        <div className="flex items-center gap-2" style={{ marginTop: 10, fontSize: 11, color: 'var(--color-accent-attack)' }}>
          <span className="live-dot" style={{ width: 6, height: 6 }} />
          Monitoring observation space in real-time
        </div>
      )}
    </div>
  );
}
