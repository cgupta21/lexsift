import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { EXPERIMENTAL_INFERENCE_ENABLED } from './inference/modelManifest';
import './styles/global.css';

if (
  typeof window !== 'undefined' &&
  'serviceWorker' in navigator &&
  (import.meta.env.PROD || EXPERIMENTAL_INFERENCE_ENABLED)
) {
  window.addEventListener('load', () => {
    void navigator.serviceWorker.register('/sw.js').catch(() => {
      // Service worker registration is progressive; ignore if blocked by browser policy
    });
  });
}

const rootElement = document.getElementById('root');
if (!rootElement) {
  throw new Error('Root element #root not found');
}

createRoot(rootElement).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
