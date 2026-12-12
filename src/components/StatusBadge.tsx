import { AlertTriangle, CheckCircle2, ShieldAlert, XCircle } from 'lucide-react';
import type { FirewallDecision } from '../types/neurolingo';

const STYLES: Record<
  FirewallDecision,
  { container: string; label: string; Icon: typeof CheckCircle2 }
> = {
  ALLOW: {
    container: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    label: 'ALLOW',
    Icon: CheckCircle2,
  },
  BLOCK: {
    container: 'bg-red-50 text-red-800 border-red-200',
    label: 'BLOCK',
    Icon: ShieldAlert,
  },
  HUMAN_REVIEW: {
    container: 'bg-amber-50 text-amber-800 border-amber-200',
    label: 'HUMAN_REVIEW',
    Icon: AlertTriangle,
  },
  REJECT: {
    container: 'bg-slate-100 text-slate-700 border-slate-300',
    label: 'REJECT',
    Icon: XCircle,
  },
};

export function StatusBadge({ decision }: { decision: FirewallDecision }) {
  const cfg = STYLES[decision] ?? STYLES.REJECT;
  const Icon = cfg.Icon;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium font-mono whitespace-nowrap shrink-0 ${cfg.container}`}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>{cfg.label}</span>
    </span>
  );
}
