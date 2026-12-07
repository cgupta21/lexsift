import { useEffect, useRef, type RefObject } from 'react';

/**
 * Manages modal <dialog> open/close lifecycle, initial focus, and restoration of focus
 * to the original trigger element when closed (including via Escape).
 */
export function useDialogFocus(
  dialogRef: RefObject<HTMLDialogElement | null>,
  open: boolean,
): void {
  const triggerRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) {
      return;
    }

    if (open && !wasOpenRef.current) {
      triggerRef.current =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      if (!dialog.open) {
        if (typeof dialog.showModal === 'function') {
          dialog.showModal();
        } else {
          dialog.setAttribute('open', '');
        }
      }
      const firstFocusable = dialog.querySelector<HTMLElement>(
        'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      firstFocusable?.focus();
    } else if (!open && wasOpenRef.current) {
      if (dialog.open) {
        if (typeof dialog.close === 'function') {
          dialog.close();
        } else {
          dialog.removeAttribute('open');
        }
      }
      const trigger = triggerRef.current;
      triggerRef.current = null;
      if (trigger && trigger.isConnected) {
        trigger.focus();
        // Schedule after WebKit's post-dialog.close() focus reset
        requestAnimationFrame(() => {
          if (trigger.isConnected) {
            trigger.focus();
          }
        });
      }
    }

    wasOpenRef.current = open;
  }, [dialogRef, open]);
}
