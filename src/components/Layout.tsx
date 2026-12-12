import {
  Activity,
  BarChart3,
  Languages,
  LayoutDashboard,
  Play,
  ShieldCheck,
} from 'lucide-react';
import React from 'react';

export type PageId = 'overview' | 'monitor' | 'translator' | 'firewall' | 'analytics' | 'demo';

interface NavItem {
  id: PageId;
  label: string;
  Icon: typeof LayoutDashboard;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', Icon: LayoutDashboard },
  { id: 'monitor', label: 'Live Monitor', Icon: Activity },
  { id: 'translator', label: 'Translator', Icon: Languages },
  { id: 'firewall', label: 'Firewall', Icon: ShieldCheck },
  { id: 'analytics', label: 'Analytics', Icon: BarChart3 },
  { id: 'demo', label: 'Demo', Icon: Play },
];

const PAGE_TITLES: Record<PageId, string> = {
  overview: 'Overview',
  monitor: 'Live Monitor',
  translator: 'Semantic Translator',
  firewall: 'Firewall & Policy',
  analytics: 'Evaluation Analytics',
  demo: 'Interactive Scenarios',
};

export function Layout({
  activePage,
  onNavigate,
  onQuickSimulate,
  simulating,
  pendingReviews,
  children,
}: {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  onQuickSimulate: () => void;
  simulating: boolean;
  pendingReviews: number;
  children: React.ReactNode;
}) {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col lg:flex-row">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-60 lg:flex-col lg:fixed lg:inset-y-0 bg-white border-r border-slate-200">
        <div className="h-16 flex items-center px-6 border-b border-slate-200">
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault();
              onNavigate('overview');
            }}
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            NeuroLingo
          </a>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ id, label, Icon }) => {
            const active = activePage === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onNavigate(id)}
                aria-current={active ? 'page' : undefined}
                className={`w-full flex items-center justify-between px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-teal-50 text-teal-800'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{label}</span>
                </span>
                {id === 'firewall' && pendingReviews > 0 ? (
                  <span className="font-mono tabular-nums text-xs text-amber-700 font-semibold">
                    {pendingReviews}
                  </span>
                ) : null}
              </button>
            );
          })}
        </nav>

        <div className="px-5 py-4 border-t border-slate-200 text-xs text-slate-500 space-y-1">
          <p className="font-medium text-slate-700">Semantic-Belief Firewall</p>
          <p>KL-divergence translation · 144-sentence vocabulary</p>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 lg:pl-60 flex flex-col min-w-0">
        {/* Strict 3-zone Top Header */}
        <header className="sticky top-0 z-20 h-16 bg-white border-b border-slate-200 px-4 sm:px-8 flex items-center justify-between gap-8">
          <div className="flex items-center gap-3 min-w-0">
            <span className="lg:hidden font-display text-base font-bold text-slate-900 whitespace-nowrap shrink-0">
              NeuroLingo
            </span>
            <span className="hidden lg:inline text-sm text-slate-400">Workspace</span>
            <span className="text-slate-300" aria-hidden="true">
              /
            </span>
            <h1 className="text-sm sm:text-base font-semibold text-slate-900 truncate">
              {PAGE_TITLES[activePage]}
            </h1>
          </div>

          <nav className="hidden md:flex lg:hidden items-center gap-4 text-sm font-medium text-slate-600">
            {NAV_ITEMS.slice(0, 5).map(({ id, label }) => (
              <button
                key={id}
                type="button"
                onClick={() => onNavigate(id)}
                className={`whitespace-nowrap shrink-0 ${
                  activePage === id ? 'text-teal-700 font-semibold' : 'hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={onQuickSimulate}
              disabled={simulating}
              className="px-4 py-2 text-xs sm:text-sm font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              {simulating ? 'Simulating...' : 'Simulate Batch'}
            </button>
          </div>
        </header>

        {/* Mobile Navigation Bar (compact, below header) */}
        <nav
          className="lg:hidden bg-white border-b border-slate-200 px-3 py-2 flex items-center gap-1 overflow-x-auto"
          aria-label="Mobile navigation"
        >
          {NAV_ITEMS.map(({ id, label }) => {
            const active = activePage === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onNavigate(id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 ${
                  active ? 'bg-teal-50 text-teal-800' : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {label}
              </button>
            );
          })}
        </nav>

        <main className="flex-1 px-4 sm:px-8 py-6 max-w-7xl w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
