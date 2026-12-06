import { useCallback, useState } from 'react';
import { BenchmarksView } from './components/BenchmarksView';
import { DetectorView } from './components/DetectorView';
import { EngineView } from './components/EngineView';
import { Footer } from './components/Footer';
import { Header } from './components/Header';
import { MethodView } from './components/MethodView';
import { PrivacyDialog } from './components/PrivacyDialog';
import { useBrowserInference } from './hooks/useBrowserInference';
import { useDocumentInput } from './hooks/useDocumentInput';
import { useOcrManager } from './hooks/useOcrManager';
import type { ViewId } from './types/workspace';

export function App() {
  const [activeView, setActiveView] = useState<ViewId>('detector');
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const ocrManager = useOcrManager();
  const documentInput = useDocumentInput(Boolean(ocrManager.status?.installed));
  const browserInference = useBrowserInference();

  const handleNavigate = useCallback((view: ViewId) => {
    setActiveView(view);
    window.scrollTo(0, 0);
  }, []);

  return (
    <>
      <Header activeView={activeView} onNavigate={handleNavigate} />
      <main>
        {activeView === 'detector' && (
          <DetectorView input={documentInput} inference={browserInference} ocr={ocrManager} />
        )}
        {activeView === 'method' && <MethodView />}
        {activeView === 'benchmarks' && <BenchmarksView />}
        {activeView === 'engine' && <EngineView inference={browserInference} ocr={ocrManager} />}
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
