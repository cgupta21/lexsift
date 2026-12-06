import { useCallback, useState } from 'react';
import { BenchmarksView } from './components/BenchmarksView';
import { DetectorView } from './components/DetectorView';
import { EngineView } from './components/EngineView';
import { Footer } from './components/Footer';
import { Header } from './components/Header';
import { MethodView } from './components/MethodView';
import { PrivacyDialog } from './components/PrivacyDialog';
import { useDocumentInput } from './hooks/useDocumentInput';
import type { ViewId } from './types/workspace';

export function App() {
  const [activeView, setActiveView] = useState<ViewId>('detector');
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const documentInput = useDocumentInput();

  const handleNavigate = useCallback((view: ViewId) => {
    setActiveView(view);
    window.scrollTo(0, 0);
  }, []);

  return (
    <>
      <Header activeView={activeView} onNavigate={handleNavigate} />
      <main>
        {activeView === 'detector' && <DetectorView input={documentInput} />}
        {activeView === 'method' && <MethodView />}
        {activeView === 'benchmarks' && <BenchmarksView />}
        {activeView === 'engine' && <EngineView />}
      </main>
      <Footer
        onNavigate={handleNavigate}
        onOpenPrivacy={() => {
          setPrivacyOpen(true);
        }}
      />
      <PrivacyDialog
        open={privacyOpen}
        onClose={() => {
          setPrivacyOpen(false);
        }}
      />
    </>
  );
}
