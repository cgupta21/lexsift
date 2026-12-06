# LEXSIFT — Client-Side Report Export (Phase 08)

## 1. Export Formats (`src/reporting/reportExporter.ts` & `src/components/ExportReportDialog.tsx`)

All report generation runs 100% client-side in the browser (works offline, zero uploads, zero automatic persistence):
- **PDF (`exportReportPdfBytes`)**: Pure-TypeScript multi-page PDF 1.4 generator (`/Type1 /BaseFont /Helvetica`, valid `xref` table and `%%EOF`) with zero external PDF-writing dependencies.
- **JSON (`exportReportJson`)**: Structured `schemaVersion: "1.0"` payload with document metadata, timestamp, overall assessment, passage distribution counts, warnings, model ID/revision (`f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db`), calibration limitations, and `passages`.
- **CSV (`exportReportCsv`)**: RFC 4180 CSV with **formula injection neutralization** (`escapeCsvCell` prefixes leading `=`, `+`, `-`, `@`, `\t`, `\r` with `'`).
- **TXT (`exportReportTxt`)**: Clean plain-text report summarizing metadata, assessment, coverage, limitations, warnings, and passage evidence.

## 2. Privacy & Security Controls

- **Original Text Excluded by Default**: `includeOriginalText` defaults to `false` across JSON, CSV, TXT, PDF, and `Copy summary`; users must explicitly opt in via `#export-include-text` in `ExportReportDialog`.
- **Filename Sanitization**: `sanitizeReportFilename()` strips directory traversal (`../`, `..\\`), extensions, and unsafe characters.
- **Responsible Claims**: Every exported report and clipboard summary includes the disclaimer that LEXSIFT estimates statistical/linguistic patterns and cannot prove authorship, plagiarism, or misconduct.
