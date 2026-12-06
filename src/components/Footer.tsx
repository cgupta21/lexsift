import type { ViewId } from '../types/workspace';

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
      <span>Local-first · No analytics · UI prototype</span>
      <button type="button" id="privacy-btn" onClick={onOpenPrivacy}>
        Privacy
      </button>
    </footer>
  );
}
