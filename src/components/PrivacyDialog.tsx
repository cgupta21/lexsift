import { useRef } from 'react';
import { useDialogFocus } from '../hooks/useDialogFocus';

interface PrivacyDialogProps {
  open: boolean;
  onClose: () => void;
}

export function PrivacyDialog({ open, onClose }: PrivacyDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  useDialogFocus(dialogRef, open);

  return (
    <dialog ref={dialogRef} id="privacy" aria-labelledby="privacy-title" onClose={onClose}>
      <h2 id="privacy-title">Privacy</h2>
      <p>
        LEXSIFT runs entirely in your browser. Document extraction, OCR, and on-device AI analysis
        happen locally with no document uploads, no analytics, and no account required. Reloading
        clears your current input.
      </p>
      <button id="close-privacy" type="button" className="primary" onClick={onClose}>
        Close
      </button>
    </dialog>
  );
}
