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
        This prototype processes TXT and Markdown locally. It does not send text or documents to
        a server, use analytics, or persist input. Reloading clears your content. Future model
        distribution and processing will require separate verification.
      </p>
      <button id="close-privacy" type="button" className="primary" onClick={onClose}>
        Close
      </button>
    </dialog>
  );
}
