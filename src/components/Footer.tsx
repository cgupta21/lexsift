import type { ViewId } from '../types/workspace';
import { APP_VERSION } from '../version';

interface FooterProps {
  onNavigate: (view: ViewId) => void;
  onOpenPrivacy: () => void;
}

export function Footer({ onNavigate, onOpenPrivacy }: FooterProps) {
  return (
    <footer>
      <a
        className="brand small"
        href="#"
        onClick={(event) => {
          event.preventDefault();
          onNavigate('detector');
        }}
      >
        <img src="assets/logo-mark.svg" alt="" />
        <strong>
          LEX<span>SIFT</span>
        </strong>
      </a>
      <span>
        Runs entirely in your browser · No document uploads · No account required · On-device AI
        analysis · Beta · v{APP_VERSION}
      </span>
      <nav aria-label="Footer links" style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', alignItems: 'center' }}>
        <button
          type="button"
          className="text-btn"
          onClick={() => {
            onNavigate('method');
          }}
        >
          Methodology
        </button>
        <button
          type="button"
          className="text-btn"
          onClick={() => {
            onNavigate('benchmarks');
          }}
        >
          Model limitations
        </button>
        <button type="button" id="privacy-btn" onClick={onOpenPrivacy}>
          Privacy
        </button>
        <a href="https://github.com/cgupta21" target="_blank" rel="noreferrer">
          GitHub
        </a>
      </nav>
    </footer>
  );
}
