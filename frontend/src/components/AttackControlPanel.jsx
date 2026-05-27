import { useState, useEffect, useRef, useCallback } from 'react';
import { Zap, Dna, Syringe, Timer, Play, Square, ChevronRight } from 'lucide-react';
import { startAttack, getAttackStatus } from '../services/api';

const ATTACK_TYPES = [
  { id: 'GLA', name: 'GLA', fullName: 'Gradient Latent Attack', Icon: Zap, description: 'White-box gradient attack on latent space', detail: 'Perturbs world model latent states using backpropagated gradients.', color: '#FF6B6B', bg: 'rgba(255,107,107,0.08)', border: 'rgba(255,107,107,0.25)' },
  { id: 'GAN', name: 'GAN Poisoner', fullName: 'GAN-Style Poisoner', Icon: Dna, description: 'GAN-style stealthy weight corruption', detail: 'Trains a generator to corrupt world model weights.', color: '#c084fc', bg: 'rgba(192,132,252,0.08)', border: 'rgba(192,132,252,0.25)' },
  { id: 'Replay', name: 'Replay Poison', fullName: 'Replay Buffer Injection', Icon: Syringe, description: 'Gradual replay buffer injection', detail: 'Slowly injects adversarial transitions into the replay buffer.', color: '#fb923c', bg: 'rgba(251,146,60,0.08)', border: 'rgba(251,146,60,0.25)' },
  { id: 'Temporal', name: 'Temporal Attack', fullName: 'Temporal Coherence Break', Icon: Timer, description: 'Breaks Markov property in latent space', detail: 'Injects temporal inconsistencies that break the Markov assumption.', color: '#34d399', bg: 'rgba(52,211,153,0.08)', border: 'rgba(52,211,153,0.25)' }
];

const ENVIRONMENTS = ['MiniGrid-Empty-8x8-v0', 'Cheetah-run', 'Walker-walk', 'Hopper-hop'];

export default function AttackControlPanel({ attackActive, setAttackActive, currentAttack, setCurrentAttack, attackBudget, setAttackBudget, currentEnvironment, setCurrentEnvironment }) {
  const [selectedAttack, setSelectedAttack] = useState('GLA');
  const [progress, setProgress] = useState(0);
  const [logs, setLogs] = useState([]);
  const [jobId, setJobId] = useState(null);
  const logRef = useRef(null);

  const appendLogs = useCallback((newLogs) => {
    setLogs(newLogs.map((msg, i) => ({ msg, type: msg.includes('ASR') ? 'error' : 'info' })));
    setTimeout(() => {
      if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
    }, 50);
  }, []);

  const handleLaunch = async () => {
    if (attackActive) return;
    setAttackActive(true);
    setCurrentAttack(selectedAttack);
    setProgress(0);
    setLogs([{ msg: 'Launching attack via API gateway...', type: 'system' }]);

    try {
      const res = await startAttack({ attack_type: selectedAttack, epsilon: attackBudget, environment: currentEnvironment });
      if (res.job_id) {
        setJobId(res.job_id);
      }
    } catch (e) {
      setLogs([{ msg: 'Error launching attack', type: 'error' }]);
      setAttackActive(false);
    }
  };

  const handleStop = () => {
    setAttackActive(false);
    setJobId(null);
    setLogs(prev => [...prev, { msg: 'Attack stopped locally.', type: 'warning' }]);
  };

  // Poll status
  useEffect(() => {
    let interval;
    if (attackActive && jobId) {
      interval = setInterval(async () => {
        try {
          const status = await getAttackStatus(jobId);
          appendLogs(status.log_lines || []);
          if (status.total_steps > 0) {
            setProgress(Math.min(100, (status.step / status.total_steps) * 100));
          }
          if (status.status === 'completed') {
            setAttackActive(false);
            setJobId(null);
          }
        } catch (e) {
          console.error("Failed to fetch attack status", e);
        }
      }, 2000); // 2 second polling as requested
    }
    return () => clearInterval(interval);
  }, [attackActive, jobId, appendLogs, setAttackActive]);

  return (
    <div style={{ background: 'var(--glass-bg)', border: attackActive ? '1px solid rgba(255,107,107,0.4)' : '1px solid var(--glass-border)', borderRadius: 'var(--radius-lg)', padding: '24px', boxShadow: attackActive ? 'var(--shadow-card), 0 0 40px rgba(255,107,107,0.2)' : 'var(--shadow-card)', transition: 'all 0.4s ease' }}>
      <div className="flex items-center justify-between" style={{ marginBottom: 20 }}>
        <div>
          <h3 style={{ fontSize: 15, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 2 }}>Attack Control Panel</h3>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Configure and launch adversarial attacks</div>
        </div>
        {attackActive ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, background: 'rgba(255,107,107,0.12)', border: '1px solid rgba(255,107,107,0.3)', borderRadius: 99, padding: '5px 12px', fontSize: 11, fontWeight: 700, color: 'var(--color-accent-attack)', letterSpacing: '0.06em' }}><span className="live-dot" />ATTACK RUNNING</div>
        ) : (
          <div style={{ background: 'rgba(255,255,255,0.05)', border: '1px solid var(--glass-border)', borderRadius: 99, padding: '5px 12px', fontSize: 11, fontWeight: 600, color: 'var(--text-muted)', letterSpacing: '0.06em' }}>IDLE</div>
        )}
      </div>

      <div style={{ marginBottom: 20 }}>
        <div className="section-title" style={{ marginBottom: 12 }}>Attack Type</div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          {ATTACK_TYPES.map(({ id, name, Icon, description, color, bg, border, detail }) => (
            <button key={id} onClick={() => !attackActive && setSelectedAttack(id)} disabled={attackActive} style={{ background: selectedAttack === id ? bg : 'rgba(255,255,255,0.03)', border: `1px solid ${selectedAttack === id ? border : 'var(--glass-border)'}`, borderRadius: 'var(--radius-md)', padding: '14px 12px', cursor: attackActive ? 'not-allowed' : 'pointer', textAlign: 'left', transition: 'all 0.2s ease', boxShadow: selectedAttack === id ? `0 0 16px ${color}22` : 'none', opacity: attackActive && selectedAttack !== id ? 0.4 : 1 }}>
              <div className="flex items-center gap-2" style={{ marginBottom: 6 }}><Icon size={16} color={color} /><span style={{ fontSize: 13, fontWeight: 700, color: selectedAttack === id ? color : 'var(--text-primary)' }}>{name}</span></div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.5 }}>{description}</div>
            </button>
          ))}
        </div>
      </div>

      <div style={{ marginBottom: 18 }}>
        <div className="flex items-center justify-between" style={{ marginBottom: 8 }}>
          <div className="section-title">Attack Budget (ε)</div>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: 16, fontWeight: 700, color: attackBudget > 0.15 ? 'var(--color-accent-attack)' : attackBudget > 0.07 ? 'var(--color-warning)' : 'var(--color-success)' }}>{attackBudget.toFixed(3)}</div>
        </div>
        <input type="range" min={0.01} max={0.50} step={0.005} value={attackBudget} disabled={attackActive} onChange={e => setAttackBudget(parseFloat(e.target.value))} style={{ background: `linear-gradient(to right, var(--color-primary) 0%, var(--color-primary) ${((attackBudget - 0.01) / 0.49) * 100}%, rgba(255,255,255,0.1) ${((attackBudget - 0.01) / 0.49) * 100}%, rgba(255,255,255,0.1) 100%)` }} />
      </div>

      <div style={{ marginBottom: 20 }}>
        <div className="section-title" style={{ marginBottom: 8 }}>Target Environment</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8 }}>
          {ENVIRONMENTS.map(env => (
            <button key={env} onClick={() => !attackActive && setCurrentEnvironment(env)} disabled={attackActive} style={{ background: currentEnvironment === env ? 'var(--color-primary-dim)' : 'rgba(255,255,255,0.03)', border: `1px solid ${currentEnvironment === env ? 'rgba(108,99,255,0.4)' : 'var(--glass-border)'}`, borderRadius: 'var(--radius-sm)', padding: '8px 6px', cursor: attackActive ? 'not-allowed' : 'pointer', fontSize: 11, fontWeight: 600, color: currentEnvironment === env ? 'var(--color-primary)' : 'var(--text-secondary)', textAlign: 'center', transition: 'all 0.2s ease', opacity: attackActive && currentEnvironment !== env ? 0.4 : 1 }}>{env}</button>
          ))}
        </div>
      </div>

      <div className="flex gap-3" style={{ marginBottom: 16 }}>
        {!attackActive ? (
          <button className="btn btn-attack" style={{ flex: 1, justifyContent: 'center', padding: '13px 20px', fontSize: 14 }} onClick={handleLaunch}><Play size={16} />LAUNCH ATTACK</button>
        ) : (
          <button className="btn btn-stop" style={{ flex: 1, justifyContent: 'center', padding: '13px 20px', fontSize: 14 }} onClick={handleStop}><Square size={14} fill="currentColor" />STOP ATTACK</button>
        )}
      </div>

      {(attackActive || progress > 0) && (
        <div style={{ marginBottom: 14 }}>
          <div className="flex justify-between" style={{ marginBottom: 6 }}>
            <span style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>{progress < 100 ? 'Running...' : 'Complete ✓'}</span>
            <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--color-accent-attack)', fontFamily: 'var(--font-mono)' }}>{progress.toFixed(0)}%</span>
          </div>
          <div className="progress-bar-track"><div className="progress-bar-fill progress-bar-fill-attack" style={{ width: `${progress}%` }} /></div>
        </div>
      )}

      <div>
        <div className="section-title" style={{ marginBottom: 8 }}>Attack Log</div>
        <div ref={logRef} className="terminal" style={{ maxHeight: 180 }}>
          {logs.length === 0 ? <span style={{ color: 'rgba(255,255,255,0.2)' }}>$ Awaiting attack launch...</span> : logs.map((entry, i) => (
            <div key={i} className={`terminal-line ${entry.type}`}><span className="terminal-prompt">$</span>{entry.msg}</div>
          ))}
          {attackActive && progress < 100 && <span style={{ color: 'rgba(160,255,160,0.5)', animation: 'live-blink 1s ease infinite' }}>▊</span>}
        </div>
      </div>
    </div>
  );
}
