import { useEffect, useRef } from 'react';

interface PrivacyDialogProps {
  open: boolean;
  onClose: () => void;
}

export function PrivacyDialog({ open, onClose }: PrivacyDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) {
      return;
    }

    if (open && !dialog.open) {
      if (typeof dialog.showModal === 'function') {
        dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    } else if (!open && dialog.open) {
      if (typeof dialog.close === 'function') {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    }
  }, [open]);

  return (
    <dialog ref={dialogRef} id="privacy" onClose={onClose}>
      <h2>Privacy</h2>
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
