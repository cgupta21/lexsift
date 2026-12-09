import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';

export interface LocalHttpsModelServer {
  port: number;
  close: () => Promise<void>;
}

function getOrCreateTestCert(): { key: Buffer; cert: Buffer } {
  const dir = path.join(os.tmpdir(), 'lexsift-e2e-https');
  const keyPath = path.join(dir, 'key.pem');
  const certPath = path.join(dir, 'cert.pem');
  if (!fs.existsSync(keyPath) || !fs.existsSync(certPath)) {
    fs.mkdirSync(dir, { recursive: true });
    const opensslBin = fs.existsSync('C:\\Program Files\\Git\\usr\\bin\\openssl.exe')
      ? 'C:\\Program Files\\Git\\usr\\bin\\openssl.exe'
      : 'openssl';
    execFileSync(opensslBin, [
      'req',
      '-x509',
      '-newkey',
      'rsa:2048',
      '-keyout',
      keyPath,
      '-out',
      certPath,
      '-days',
      '7',
      '-nodes',
      '-subj',
      '/CN=127.0.0.1',
      '-addext',
      'subjectAltName=IP:127.0.0.1,DNS:localhost',
    ]);
  }
  return {
    key: fs.readFileSync(keyPath),
    cert: fs.readFileSync(certPath),
  };
}

export async function startLocalHttpsModelServer(bundleDir: string): Promise<LocalHttpsModelServer> {
  const { key, cert } = getOrCreateTestCert();
  const modelPath = path.join(bundleDir, 'model_int8.onnx');
  const modelSize = fs.statSync(modelPath).size;

  const server = https.createServer({ key, cert }, (req, res) => {
    if (req.method === 'OPTIONS') {
      res.writeHead(204, { 'Access-Control-Allow-Origin': '*' });
      res.end();
      return;
    }
    if (req.url === '/cas-bridge/model_int8.onnx') {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(modelSize),
        'Access-Control-Allow-Origin': '*',
      });
      fs.createReadStream(modelPath).pipe(res);
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const port = await new Promise<number>((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve(addr && typeof addr === 'object' ? addr.port : 0);
    });
  });

  return {
    port,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => {
          resolve();
        });
      }),
  };
}
