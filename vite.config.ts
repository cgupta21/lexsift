import fs from 'node:fs';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

const pkg = JSON.parse(fs.readFileSync(path.resolve(__dirname, 'package.json'), 'utf-8')) as {
  version: string;
  dependencies?: Record<string, string>;
};
const ortRuntimeVersion = pkg.dependencies?.['onnxruntime-web'] ?? '1.31.1';

const MIME_TYPES: Record<string, string> = {
  '.json': 'application/json; charset=utf-8',
  '.onnx': 'application/octet-stream',
  '.wasm': 'application/wasm',
  '.mjs': 'application/javascript; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

function serveDirectoryPrefix(urlPrefix: string, targetDir: string) {
  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const reqUrl = (req.url ?? '').split('?')[0] ?? '';
    if (!reqUrl.startsWith(urlPrefix)) {
      next();
      return;
    }
    const relPath = reqUrl.slice(urlPrefix.length).replace(/^\/+/, '');
    const safePath = path.normalize(relPath);
    if (safePath.startsWith('..') || path.isAbsolute(safePath)) {
      res.statusCode = 403;
      res.end('Forbidden');
      return;
    }
    const fullPath = path.join(targetDir, safePath);
    if (!fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
      res.statusCode = 404;
      res.end('Not Found');
      return;
    }
    const ext = path.extname(fullPath).toLowerCase();
    res.setHeader('Content-Type', MIME_TYPES[ext] ?? 'application/octet-stream');
    res.setHeader('Content-Length', String(fs.statSync(fullPath).size));
    res.setHeader('Access-Control-Allow-Origin', '*');
    fs.createReadStream(fullPath).pipe(res);
  };
}

function localExperimentalInferencePlugin(): Plugin {
  const modelDir = path.resolve(__dirname, 'research/onnx_exports/fakespot-roberta-prod');
  const ortWasmDir = path.resolve(__dirname, 'node_modules/onnxruntime-web/dist');

  return {
    name: 'lexsift-local-experimental-models',
    configureServer(server) {
      if (process.env.VITE_ENABLE_EXPERIMENTAL_INFERENCE !== 'true') {
        return;
      }
      server.middlewares.use(serveDirectoryPrefix('/local-models/fakespot-roberta-int8/', modelDir));
      server.middlewares.use(serveDirectoryPrefix('/ort-wasm/', ortWasmDir));
    },
    configurePreviewServer(server) {
      if (process.env.VITE_ENABLE_EXPERIMENTAL_INFERENCE !== 'true') {
        return;
      }
      server.middlewares.use(serveDirectoryPrefix('/local-models/fakespot-roberta-int8/', modelDir));
      server.middlewares.use(serveDirectoryPrefix('/ort-wasm/', ortWasmDir));
    },
    generateBundle(_options, bundle) {
      // Exclude >25 MiB asyncify/jsep WASM variants unsupported on Cloudflare Pages;
      // single-threaded WASM uses ort-wasm-simd-threaded.wasm (14.16 MiB).
      for (const fileName of Object.keys(bundle)) {
        if (
          fileName.endsWith('.wasm') &&
          (fileName.includes('.asyncify') || fileName.includes('.jsep'))
        ) {
          Reflect.deleteProperty(bundle, fileName);
        }
      }
    },
    writeBundle(options) {
      const outDir = options.dir ?? path.resolve(__dirname, 'dist');
      const targetWasmDir = path.join(outDir, 'ort-wasm');
      fs.mkdirSync(targetWasmDir, { recursive: true });
      for (const fileName of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
        const srcPath = path.join(ortWasmDir, fileName);
        if (fs.existsSync(srcPath)) {
          fs.copyFileSync(srcPath, path.join(targetWasmDir, fileName));
        }
      }
      const swDistPath = path.join(outDir, 'sw.js');
      if (fs.existsSync(swDistPath)) {
        const swContent = fs.readFileSync(swDistPath, 'utf-8');
        const versionedSw = swContent.replace(
          /const SHELL_CACHE_NAME = '[^']+';/,
          `const SHELL_CACHE_NAME = 'lexsift-shell-v${pkg.version}';`,
        );
        fs.writeFileSync(swDistPath, versionedSw, 'utf-8');
      }
    },
  };
}

export default defineConfig({
  define: {
    __APP_VERSION__: JSON.stringify(pkg.version),
    __ORT_RUNTIME_VERSION__: JSON.stringify(ortRuntimeVersion),
  },
  plugins: [react(), localExperimentalInferencePlugin()],
  worker: {
    format: 'es',
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
