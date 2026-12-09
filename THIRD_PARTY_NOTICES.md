# Third-Party Notices

LEXSIFT incorporates or downloads the following third-party models and open-source software packages. Each component remains governed by its respective license.

## Machine Learning Model & Language Assets

| Component | Origin / Package | License |
| --- | --- | --- |
| AI Text Detection Model | `fakespot-ai/roberta-base-ai-text-detection-v1` (INT8 ONNX hosted at `cgupta21/lexsift-roberta-onnx-int8`) | Apache-2.0 |
| English OCR Language Data | `eng.traineddata.gz` (Tesseract OCR `tessdata_fast`) | Apache-2.0 |

### Apache License 2.0 Attribution
The production AI text detection model is derived from `fakespot-ai/roberta-base-ai-text-detection-v1` (revision `f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`), licensed under the Apache License, Version 2.0. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.

## Runtime & Extraction Dependencies

| Package | Version | Purpose | License |
| --- | --- | --- | --- |
| `onnxruntime-web` | `1.31.1` | WebAssembly ONNX inference runtime | MIT |
| `@huggingface/transformers` | `4.3.2` | Tokenizer & transformer utilities | Apache-2.0 |
| `pdfjs-dist` | `6.5.438` | Client-side PDF parsing | Apache-2.0 |
| `mammoth` | `1.13.1` | Client-side `.docx` extraction | BSD-2-Clause |
| `tesseract.js` | `7.0.0` | Client-side OCR engine | Apache-2.0 |
| `react` / `react-dom` | `^19.0.0` | UI rendering | MIT |

## Fonts & Icons

- **Typography**: System sans-serif stack (`Arial, Helvetica, sans-serif`) — no external web fonts are loaded.
- **Icons & Logo**: Original inline SVG icons and LEXSIFT logo mark (`public/assets/logo-mark.svg`).
