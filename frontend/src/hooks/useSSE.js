import { useState, useEffect, useRef, useMemo } from 'react';
import { getMetricsSummary } from '../services/api';

export default function useSSE({ attackActive, defenseActive }) {
  const [metrics, setMetrics] = useState({});
  const [connected, setConnected] = useState(false);
  const intervalRef = useRef(null);

  // Stabilize defenseActive to avoid infinite re-renders from object reference changes
  const defenseKey = useMemo(() => JSON.stringify(defenseActive), [defenseActive]);

  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const data = await getMetricsSummary();
        // Mappings based on the response format
        setMetrics({
          attackSuccessRate: ((data.asr ?? data.attack_success_rate ?? 0) * 100),
          stealthinessScore: data.kl_divergence ?? data.ss ?? 0,
          policyDegradation: ((data.policy_degradation ?? data.pd ?? 0) * 100),
          detectionRate: ((data.detection_rate ?? data.dr ?? 0) * 100),
          falsePositiveRate: ((data.false_positives ?? data.fpr ?? 0) * 100),
          certifiedRadius: data.certified_radius ?? 0,
          defenseOverhead: data.overhead ?? data.defense_overhead ?? 1.0,
          isRealMode: !!data.isRealMode || true
        });
        setConnected(!!data.isRealMode);
      } catch (e) {
        console.error("Error fetching metrics", e);
        setConnected(false);
      }
    };

    fetchMetrics(); // Fetch immediately on mount or dependency change

    if (intervalRef.current) clearInterval(intervalRef.current);
    
    // Polling every 2 seconds if attack is running
    intervalRef.current = setInterval(() => {
      fetchMetrics();
    }, 2000);

    return () => clearInterval(intervalRef.current);
  }, [attackActive, defenseKey]);

  return { metrics, connected };
}
