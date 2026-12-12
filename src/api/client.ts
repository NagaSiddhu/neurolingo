import type {
  ExperimentsResults,
  HealthResponse,
  MessageRecord,
  OverviewStats,
  PipelineResponse,
  PolicyRule,
  PolicyState,
  ReviewAction,
} from '../types/neurolingo';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error((errBody as { error?: string }).error || `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => request<HealthResponse>('/api/health'),

  getOverviewStats: () => request<OverviewStats>('/api/stats/overview'),

  listMessages: (params?: { status?: string; limit?: number; offset?: number }) => {
    const q = new URLSearchParams();
    if (params?.status && params.status !== 'ALL') q.set('status', params.status);
    if (params?.limit !== undefined) q.set('limit', String(params.limit));
    if (params?.offset !== undefined) q.set('offset', String(params.offset));
    const qs = q.toString();
    return request<{ items: MessageRecord[]; total: number }>(`/api/messages${qs ? `?${qs}` : ''}`);
  },

  getMessage: (id: string) => request<MessageRecord>(`/api/messages/${encodeURIComponent(id)}`),

  simulateMessages: (payload: {
    n?: number;
    mode: 'normal' | 'violation' | 'corrupted' | 'swap';
    firewall_enabled?: boolean;
    corrupted_kind?: 'ood' | 'invalid';
  }) =>
    request<{
      mode: string;
      count: number;
      records: PipelineResponse[];
      swap_pairs?: { original: PipelineResponse; swapped: PipelineResponse }[];
    }>('/api/messages/simulate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  processVector: (payload: { vector: (number | null)[]; model_version?: string }) =>
    request<PipelineResponse>('/api/messages/process', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  reviewMessage: (id: string, action: ReviewAction) =>
    request<MessageRecord>(`/api/messages/${encodeURIComponent(id)}/review`, {
      method: 'POST',
      body: JSON.stringify({ action }),
    }),

  getPolicy: () => request<PolicyState>('/api/policy'),

  updatePolicy: (payload: {
    rules: PolicyRule[];
    tau_block: number;
    tau_entropy: number;
    tau_kl: number;
    enabled: boolean;
  }) =>
    request<PolicyState>('/api/policy', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),

  getExperimentResults: () => request<ExperimentsResults>('/api/experiments/results'),

  runExperiments: (seeds?: number[]) =>
    request<{ status: string; job: { running: boolean; jobId: string | null } }>('/api/experiments/run', {
      method: 'POST',
      body: JSON.stringify({ experiment_id: 'all', seeds }),
    }),

  getExperimentStatus: () =>
    request<{ running: boolean; jobId: string | null; startedAt: string | null; completedAt: string | null; error: string | null }>(
      '/api/experiments/status',
    ),
};
