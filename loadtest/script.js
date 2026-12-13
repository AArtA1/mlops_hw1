// One load level: a constant number of users sending requests back to back.
// Env: BASE_URL, VUS, DURATION, BATCH
import http from 'k6/http';
import { check } from 'k6';

const URL = `${__ENV.BASE_URL}/v2/models/california-housing/infer`;
const BATCH = Number(__ENV.BATCH || 1);
const PARAMS = { headers: { 'Content-Type': 'application/json' } };

export const options = {
  vus: Number(__ENV.VUS || 10),
  duration: __ENV.DURATION || '15s',
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)', 'max'],
};

// Ranges that cover most districts of the dataset.
const RANGES = [[0.5, 10], [1, 52], [2, 9], [0.8, 1.5], [100, 4000], [1.5, 5], [32.6, 41.9], [-124.3, -114.4]];

function payload() {
  const data = [];
  for (let i = 0; i < BATCH; i++) {
    for (const [low, high] of RANGES) {
      data.push(Number((low + Math.random() * (high - low)).toFixed(4)));
    }
  }
  return JSON.stringify({ inputs: [{ name: 'input', shape: [BATCH, 8], datatype: 'FP32', data }] });
}

// Prepared once per user, so that k6 spends its time on requests and not on JSON.
const BODIES = Array.from({ length: 20 }, payload);

export default function () {
  const response = http.post(URL, BODIES[__ITER % BODIES.length], PARAMS);
  check(response, {
    'status is 200': (r) => r.status === 200,
    'one prediction per row': (r) => r.status === 200 && r.json('outputs.0.shape.0') === BATCH,
  });
}

export function handleSummary(data) {
  const m = data.metrics;
  const t = m.http_req_duration.values;
  return {
    stdout: JSON.stringify({
      requests: m.http_reqs.values.count,
      rps: m.http_reqs.values.rate,
      failed: m.http_req_failed.values.rate,
      checks: m.checks.values.rate,
      p50: t['p(50)'],
      p95: t['p(95)'],
      p99: t['p(99)'],
      max: t.max,
    }) + '\n',
  };
}
