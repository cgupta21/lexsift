import fs from 'node:fs';
import path from 'node:path';

const MAX_BYTES = 25 * 1024 * 1024; // 25 MiB Cloudflare Pages individual file limit
const distDir = path.resolve(process.cwd(), 'dist');

if (!fs.existsSync(distDir)) {
  console.error('dist/ directory not found. Run npm run build first.');
  process.exit(1);
}

const oversized = [];
const allFiles = [];

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full);
    } else if (entry.isFile()) {
      const size = fs.statSync(full).size;
      const rel = path.relative(distDir, full).replace(/\\/g, '/');
      allFiles.push({ rel, size });
      if (size > MAX_BYTES) {
        oversized.push({ rel, size });
      }
    }
  }
}

walk(distDir);

console.log(`Checked ${String(allFiles.length)} files in dist/ against 25 MiB Cloudflare Pages limit.`);
for (const file of allFiles.sort((a, b) => b.size - a.size).slice(0, 8)) {
  console.log(`  ${file.rel}: ${(file.size / (1024 * 1024)).toFixed(2)} MiB`);
}

if (oversized.length > 0) {
  console.error('\nERROR: The following dist/ files exceed 25 MiB:');
  for (const file of oversized) {
    console.error(`  - ${file.rel} (${(file.size / (1024 * 1024)).toFixed(2)} MiB)`);
  }
  process.exit(1);
}

console.log('Cloudflare Pages 25 MiB asset-size check PASSED.');
