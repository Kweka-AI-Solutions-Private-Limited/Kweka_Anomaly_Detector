import { apiClient } from './client';

export interface CompanyContext {
  company_name?: string;
  industry?: string;
  products?: any[];
  return_url?: string;
  [key: string]: any;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  user_id: string;
  user: Record<string, any>;
  company_id?: string | null;
  workspace_id?: string | null;
  company_context?: CompanyContext | null;
}

export function getStoredCompanyContext(): CompanyContext | null {
  try {
    const raw = localStorage.getItem('company_context');
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function isSsoSession(): boolean {
  return Boolean(
    localStorage.getItem('company_context') ||
      localStorage.getItem('company_id') ||
      localStorage.getItem('workspace_id')
  );
}

export function persistTenantSession(data: {
  company_id?: string | null;
  workspace_id?: string | null;
  company_context?: CompanyContext | null;
}): void {
  if (data.company_id) {
    localStorage.setItem('company_id', data.company_id);
  }
  if (data.workspace_id) {
    localStorage.setItem('workspace_id', data.workspace_id);
  }
  if (data.company_context && Object.keys(data.company_context).length > 0) {
    localStorage.setItem('company_context', JSON.stringify(data.company_context));
  }
}

export function clearAuthStorage(): void {
  localStorage.removeItem('auth_token');
  localStorage.removeItem('token');
  localStorage.removeItem('user_id');
  localStorage.removeItem('user_name');
  localStorage.removeItem('user_email');
  localStorage.removeItem('user_profile');
  localStorage.removeItem('company_id');
  localStorage.removeItem('workspace_id');
  localStorage.removeItem('company_context');
}

export async function exchangeAuthCode(code: string): Promise<AuthTokenResponse> {
  const response = await apiClient.post<AuthTokenResponse>('/api/auth/exchange', {
    code,
    exchange_code: code,
  });
  if (response.data.access_token) {
    const token = response.data.access_token;
    const userId = response.data.user_id;
    const userObj = response.data.user || {};

    localStorage.setItem('auth_token', token);
    localStorage.setItem('token', token);
    localStorage.setItem('user_id', userId);
    persistTenantSession(response.data);

    const firstName = userObj.first_name || '';
    const lastName = userObj.last_name || '';
    const combinedName = `${firstName} ${lastName}`.trim();
    let name = combinedName || userObj.name || userObj.full_name || userObj.display_name;

    if (!name || name === userId || /^[0-9a-fA-F]{16,}$/.test(name)) {
      if (userObj.email && userObj.email.includes('@')) {
        const localPart = userObj.email.split('@')[0];
        const match = localPart.match(/^([a-zA-Z]+)/);
        if (match && match[1].length >= 2) {
          name = match[1].charAt(0).toUpperCase() + match[1].slice(1).toLowerCase();
        }
      }
    }

    if (name && name !== userId && !/^[0-9a-fA-F]{16,}$/.test(name) && !name.startsWith('Operator (')) {
      localStorage.setItem('user_name', name);
    }
    if (userObj.email) {
      localStorage.setItem('user_email', userObj.email);
    }

    localStorage.setItem('user_profile', JSON.stringify({
      id: userId,
      name: name || undefined,
      email: userObj.email || undefined,
      first_name: firstName || undefined,
      last_name: lastName || undefined,
      role: userObj.role || 'user'
    }));
  }
  return response.data;
}

export async function getCurrentUser(): Promise<{
  user_id: string;
  name?: string;
  first_name?: string;
  last_name?: string;
  company?: string;
  job_title?: string;
  email?: string;
  role?: string;
  company_id?: string | null;
  workspace_id?: string | null;
  company_context?: CompanyContext | null;
  authenticated: boolean;
}> {
  const response = await apiClient.get('/api/auth/me');
  if (response.data) {
    persistTenantSession(response.data);
  }
  return response.data;
}

export function emitAgentDirectTelemetry(
  summary: Record<string, any>,
  usage?: Record<string, any>
): void {
  if (!isSsoSession()) return;
  void apiClient
    .post('/api/telemetry/agent-direct', {
      summary,
      usage: usage || {},
    })
    .catch((err) => {
      console.warn('[Telemetry] AGENT_DIRECT dispatch failed:', err);
    });
}
