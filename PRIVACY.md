# Privacy Policy

**Last Updated:** 2026-12-09

LEXSIFT is a client-side document extraction and AI-text analysis web application. This policy describes how data is handled when you use the application at `https://lexsift.pages.dev/`.

## 1. Local Text and Document Processing

- **On-Device Execution**: All text pasting, file extraction (`.txt`, `.md`, `.pdf`, `.docx`, `.rtf`), optical character recognition (OCR), tokenization, neural inference, passage highlighting, and report generation run locally inside your browser using Web Workers and WebAssembly.
- **No Document Uploads**: Uploaded files and pasted text are not transmitted to a LEXSIFT backend server or stored in any remote database.
- **Export Privacy Default**: Generated PDF, JSON, CSV, and TXT reports exclude the original document text by default unless you explicitly opt in to include it.

## 2. Network Interactions

While your document content stays on your device, the browser makes standard network requests for application delivery and opt-in model assets:

- **Cloudflare Pages**: Serves the static web application shell (`index.html`, JavaScript bundles, stylesheets, icons, and bundled ONNX Runtime WebAssembly files). Cloudflare may process standard HTTP request metadata (such as IP address and user agent) according to Cloudflare's privacy policy.
- **Hugging Face (Opt-In AI Detection)**: AI detection is inactive by default. Only after you explicitly initialize the AI engine does your browser download the `119.67 MiB` INT8 ONNX model (`cgupta21/lexsift-roberta-onnx-int8`) and tokenizer files from Hugging Face (`huggingface.co` and its CDN hosts).
- **OCR Language Assets (Opt-In OCR)**: Client-side OCR is inactive by default. Only after you explicitly initialize OCR does your browser download `eng.traineddata.gz` (`10.42 MiB`) via `tesseract.js` / `cdn.jsdelivr.net`.

## 3. Browser Storage, Cache, and Cookies

- **Cache Storage**:
  - `lexsift-shell-v*`: Caches the static application shell for offline use.
  - `lexsift-model-cache-v1`: Stores the downloaded ONNX model, tokenizer files, and ONNX Runtime WASM assets locally.
  - `lexsift-ocr-cache-v1`: Stores the downloaded English OCR language data locally.
- **Cookies & Analytics**: LEXSIFT does not use tracking cookies, advertising trackers, or third-party analytics scripts.
- **Accounts**: No user account, login, or registration is required.

## 4. Data Retention and Deletion

- Document text and analysis results exist only in browser memory during your active session and are cleared when you click **Clear results**, clear the input, or close/reload the tab.
- You can delete locally cached model and OCR assets at any time from the **Engine manager** view in the application or by clearing site data in your browser settings.

## 5. Contact

For privacy questions or concerns, please open an issue or contact the maintainer via GitHub: https://github.com/cgupta21
