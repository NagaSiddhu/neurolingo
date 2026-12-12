import { useEffect, useState } from 'react';
import { api } from './api/client';
import { Layout, type PageId } from './components/Layout';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { DemoPage } from './pages/DemoPage';
import { FirewallPage } from './pages/FirewallPage';
import { LiveMonitorPage } from './pages/LiveMonitorPage';
import { OverviewPage } from './pages/OverviewPage';
import { TranslatorPage } from './pages/TranslatorPage';
import type { MessageRecord, OverviewStats } from './types/neurolingo';

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');
  const [stats, setStats] = useState<OverviewStats | null>(null);
  const [recentMessages, setRecentMessages] = useState<MessageRecord[]>([]);
  const [loadingOverview, setLoadingOverview] = useState(true);
  const [simulatingMode, setSimulatingMode] = useState<string | null>(null);
  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);
  const [refreshSignal, setRefreshSignal] = useState(0);
  const [appError, setAppError] = useState<string | null>(null);

  const refreshOverview = async () => {
    try {
      const [ov, msgs] = await Promise.all([
        api.getOverviewStats(),
        api.listMessages({ limit: 8, offset: 0 }),
      ]);
      setStats(ov);
      setRecentMessages(msgs.items);
      setAppError(null);
    } catch (err) {
      setAppError(err instanceof Error ? err.message : 'Failed to load dashboard overview');
    } finally {
      setLoadingOverview(false);
    }
  };

  useEffect(() => {
    void refreshOverview();
  }, [refreshSignal]);

  const handleDataChanged = () => {
    setRefreshSignal((s) => s + 1);
  };

  const handleSimulateMode = async (mode: 'normal' | 'violation' | 'corrupted' | 'swap') => {
    setSimulatingMode(mode);
    setAppError(null);
    try {
      await api.simulateMessages({ n: mode === 'swap' ? 1 : 3, mode });
      handleDataChanged();
    } catch (err) {
      setAppError(err instanceof Error ? err.message : 'Simulation failed');
    } finally {
      setSimulatingMode(null);
    }
  };

  const handleQuickSimulate = async () => {
    setSimulatingMode('batch');
    setAppError(null);
    try {
      await Promise.all([
        api.simulateMessages({ n: 2, mode: 'normal' }),
        api.simulateMessages({ n: 1, mode: 'violation' }),
        api.simulateMessages({ n: 1, mode: 'corrupted', corrupted_kind: 'ood' }),
      ]);
      handleDataChanged();
    } catch (err) {
      setAppError(err instanceof Error ? err.message : 'Batch simulation failed');
    } finally {
      setSimulatingMode(null);
    }
  };

  const handleInspectMessage = (id: string) => {
    setSelectedMessageId(id);
    setActivePage('translator');
  };

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      onQuickSimulate={() => void handleQuickSimulate()}
      simulating={simulatingMode !== null}
      pendingReviews={stats?.pending_reviews ?? 0}
    >
      {appError && (
        <div
          role="alert"
          className="mb-4 flex items-center justify-between gap-4 rounded-md border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-800"
        >
          <span>{appError}</span>
          <button
            type="button"
            onClick={() => setAppError(null)}
            className="font-medium underline hover:no-underline shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}
      {activePage === 'overview' && (
        <OverviewPage
          stats={stats}
          recentMessages={recentMessages}
          loading={loadingOverview}
          onSimulateMode={(mode) => void handleSimulateMode(mode)}
          simulatingMode={simulatingMode}
          onNavigate={setActivePage}
          onSelectMessage={handleInspectMessage}
        />
      )}
      {activePage === 'monitor' && (
        <LiveMonitorPage
          onInspectMessage={handleInspectMessage}
          onDataChanged={handleDataChanged}
          refreshSignal={refreshSignal}
        />
      )}
      {activePage === 'translator' && (
        <TranslatorPage
          selectedMessageId={selectedMessageId}
          onSelectMessageId={(id) => setSelectedMessageId(id)}
          onDataChanged={handleDataChanged}
        />
      )}
      {activePage === 'firewall' && (
        <FirewallPage
          onDataChanged={handleDataChanged}
          onInspectMessage={handleInspectMessage}
          refreshSignal={refreshSignal}
        />
      )}
      {activePage === 'analytics' && <AnalyticsPage />}
      {activePage === 'demo' && <DemoPage onDataChanged={handleDataChanged} />}
    </Layout>
  );
}
