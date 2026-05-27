import axios from 'axios';

// ── Axios Client — uses Vite proxy (/api → backend at port 8000) ──
const client = axios.create({
  baseURL: '/api',
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
});

// JWT interceptor (if needed, kept for compatibility)
client.interceptors.request.use((config) => {
  const token = localStorage.getItem('jwt_token');
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

// ── API Functions ───────────────────────────────────────

export async function startAttack({ attack_type, epsilon, environment }) {
  const response = await client.post('/attack/start', { attack_type, epsilon, environment });
  return response.data; // returns { job_id, isRealMode }
}

export async function getAttackStatus(jobId) {
  const response = await client.get(`/attack/status/${jobId}`);
  return response.data; // returns { asr, kl_divergence, policy_degradation, step, total_steps, log_lines, isRealMode }
}

export async function activateDefense(type, enabled = true) {
  const response = await client.post('/defense/activate', { defense_type: type, enabled });
  return response.data;
}

export async function getLatentData() {
  const response = await client.get('/latent/data');
  return response.data; // returns { data: [...], isRealMode }
}

export async function getMetricsSummary() {
  const response = await client.get('/metrics/summary');
  return response.data;
}

export async function getPerformanceTimeline() {
  const response = await client.get('/performance/timeline');
  return response.data;
}

export default client;
