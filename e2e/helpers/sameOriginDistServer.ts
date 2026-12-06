import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

export interface SameOriginDistServer {
  baseUrl: string;
  getModelHits: () => number;
  close: () => Promise<void>;
}

const MIME_TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
};

/**
 * Serves built dist/ plus /local-models/* from research/hf_dist_bundle on a single
 * same-origin HTTP server so Chromium, Firefox, and WebKit can stream 119.67 MiB
 * without Playwright route.fulfill buffering or self-signed TLS rejections.
 */
export async function startSameOriginDistServer(
  distDir: string,
  bundleDir: string,
): Promise<SameOriginDistServer> {
  let modelHits = 0;
  const server = http.createServer((req, res) => {
    const reqPath = (req.url ?? '/').split('?')[0] ?? '/';
    let filePath: string;

    if (reqPath.startsWith('/local-models/')) {
      const rel = reqPath.slice('/local-models/'.length).replace(/[^A-Za-z0-9._-]/g, '');
      if (rel === 'model_int8.onnx') {
        modelHits += 1;
      }
      filePath = path.join(bundleDir, rel);
    } else if (reqPath.startsWith('/ort-wasm/')) {
      const rel = reqPath.slice('/ort-wasm/'.length).replace(/[^A-Za-z0-9._-]/g, '');
      filePath = path.resolve(process.cwd(), 'node_modules/onnxruntime-web/dist', rel);
    } else {
      const safeRel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
      filePath = path.join(distDir, safeRel);
      if (!filePath.startsWith(distDir)) {
        res.writeHead(403);
        res.end();
        return;
      }
    }

    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }

    const stat = fs.statSync(filePath);
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] ?? 'application/octet-stream',
      'Content-Length': String(stat.size),
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(filePath).pipe(res);
  });

  const port = await new Promise<number>((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve(addr && typeof addr === 'object' ? addr.port : 0);
    });
  });

  return {
    baseUrl: `http://127.0.0.1:${String(port)}`,
    getModelHits: () => modelHits,
    close: () =>
      new Promise<void>((resolve) => {
        server.close(() => {
          resolve();
        });
      }),
  };
}
