import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { once } from 'node:events';
import http from 'node:http';
import { parseJson, validateBaseUrl, validateKey } from './config.mjs';
import { ResponsesError, ResponsesOutput, translateRequest } from './codex-responses.mjs';
import { createGuardedFetch } from './guarded-fetch.mjs';

const LOOPBACK = '127.0.0.1';
const MAX_BODY_BYTES = 8 * 1024 * 1024;
const MAX_STREAM_BYTES = 32 * 1024 * 1024;
const MAX_REQUESTS = 8;
const HEARTBEAT_MS = 10_000;
const WRITE_TIMEOUT_MS = 15_000;
const UPSTREAM_IDLE_MS = 600_000;
const mediaType = (value) => value?.split(';', 1)[0].trim().toLowerCase();
const digest = (value) => createHash('sha256').update(value).digest();

function guard(request, bearerDigest) {
  const { headersDistinct: headers, socket } = request;
  if (socket.localAddress !== LOOPBACK || socket.remoteAddress !== LOOPBACK || headers.origin) {
    throw new ResponsesError(403, 'origin_not_allowed', 'This adapter accepts local native clients only.');
  }
  const host = socket.localPort === 80 ? [LOOPBACK, `${LOOPBACK}:80`] : [`${LOOPBACK}:${socket.localPort}`];
  if (headers.host?.length !== 1 || !host.includes(headers.host[0])) {
    throw new ResponsesError(403, 'host_not_allowed', 'Use the adapter’s explicit loopback address.');
  }
  if (headers.authorization?.length !== 1 || !timingSafeEqual(digest(headers.authorization[0]), bearerDigest)) {
    throw new ResponsesError(401, 'invalid_api_key', 'A valid adapter key is required.');
  }
}

async function readRequest(request) {
  const { headersDistinct: headers } = request;
  const lengthText = headers['content-length']?.[0];
  if (headers['transfer-encoding'] || headers['content-length']?.length !== 1 || !/^[0-9]+$/.test(lengthText)) {
    throw new ResponsesError(411, 'length_required', 'A Content-Length header is required.');
  }
  const length = Number(lengthText);
  if (length > MAX_BODY_BYTES) throw new ResponsesError(413, 'body_too_large', 'Request body is too large.');
  if (headers['content-type']?.length !== 1 || mediaType(headers['content-type'][0]) !== 'application/json') {
    throw new ResponsesError(415, 'unsupported_media_type', 'Content-Type must be application/json.');
  }

  const body = Buffer.alloc(length);
  let received = 0;
  for await (const chunk of request) {
    if (received + chunk.length > length) throw new ResponsesError(400, 'invalid_request', 'Invalid request length.');
    chunk.copy(body, received);
    received += chunk.length;
  }
  if (received !== length) throw new ResponsesError(400, 'invalid_request', 'Incomplete request body.');
  try { return parseJson(body, 'invalid_json'); }
  catch { throw new ResponsesError(400, 'invalid_json', 'Malformed or ambiguous JSON.'); }
}

function writeJson(response, id, status, value) {
  const body = JSON.stringify(value);
  const headers = {
    'Cache-Control': 'no-store',
    Connection: 'close',
    'Content-Type': 'application/json',
    'Content-Length': Buffer.byteLength(body),
    'X-Request-Id': id,
  };
  if (status === 429) headers['Retry-After'] = '1';
  response.setTimeout(WRITE_TIMEOUT_MS, () => response.destroy());
  response.writeHead(status, headers);
  response.end(body);
}

function writeError(response, id, error) {
  const type = error.status >= 500 ? 'server_error' : error.status === 401 ? 'authentication_error' :
    error.status === 429 ? 'rate_limit_error' : 'invalid_request_error';
  writeJson(response, id, error.status, { error: { type, code: error.code, message: error.message, param: null } });
}

function startStream(response, id) {
  if (response.headersSent) return;
  response.writeHead(200, {
    'Cache-Control': 'no-store',
    Connection: 'close',
    'Content-Type': 'text/event-stream',
    'X-Accel-Buffering': 'no',
    'X-Request-Id': id,
  });
}

function writeEvent(response, id, event) {
  startStream(response, id);
  response.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
}

async function waitForDrain(response, signal) {
  if (!response.writableNeedDrain) return;
  await once(response, 'drain', { signal: AbortSignal.any([signal, AbortSignal.timeout(WRITE_TIMEOUT_MS)]) });
}

function upstreamError(status) {
  if (status === 429) return new ResponsesError(429, 'stark_busy', 'Stark is busy. Retry in a moment.');
  if ([400, 413, 415, 422].includes(status)) {
    return new ResponsesError(status, 'stark_rejected_request', 'Stark rejected the translated request.');
  }
  if ([404, 503].includes(status)) {
    return new ResponsesError(503, 'model_unavailable', 'The configured model is unavailable. Check Stark.');
  }
  return new ResponsesError(502, 'stark_upstream_error', 'The adapter could not complete the request with Stark.');
}

async function upstreamHttpError(response) {
  // The guard already parses a bounded error body and allowlists Stark codes.
  // Keep its model-independent codes while supplying Codex-facing messages.
  const { error } = await response.json();
  if (error.code === 'context_length_exceeded') {
    return new ResponsesError(400, error.code, 'This conversation exceeds the Stark model context. Shorten it or start a new chat.');
  }
  if (error.code === 'tools_unsupported') {
    return new ResponsesError(400, error.code, 'The configured Stark model cannot use tools.');
  }
  return upstreamError(response.status);
}

export function createCodexServer({ upstreamBaseUrl, upstreamKey, clientKey, modelId, catalog, verifyModel, localTools = false }) {
  upstreamBaseUrl = validateBaseUrl(upstreamBaseUrl);
  validateKey(upstreamKey);
  validateKey(clientKey);
  if (upstreamKey === clientKey) throw new Error('Use different Stark and Codex adapter credentials.');
  const bearerDigest = digest(`Bearer ${clientKey}`);
  const fetchStark = createGuardedFetch({ baseUrl: upstreamBaseUrl, modelId });
  let active = 0;

  const server = http.createServer({ headersTimeout: 5000, requestTimeout: 15_000, connectionsCheckingInterval: 1000 },
    async (request, response) => {
      const id = `req_${randomUUID()}`;
      const controller = new AbortController();
      const closed = () => controller.abort();
      response.once('close', closed);
      let admitted = false;
      let output;
      let heartbeat;
      let upstreamIdle;
      try {
        guard(request, bearerDigest);
        const catalogRoute = request.method === 'GET' && /^\/v1\/models(?:\?client_version=[\w.+-]{1,80})?$/.test(request.url);
        if (!catalogRoute && (request.method !== 'POST' || request.url !== '/v1/responses')) {
          throw new ResponsesError(404, 'not_found', 'Unknown adapter route.');
        }
        if (active >= MAX_REQUESTS) throw new ResponsesError(429, 'adapter_busy', 'The adapter is busy. Retry in a moment.');
        active++;
        admitted = true;

        const signal = controller.signal;
        if (catalogRoute) {
          await verifyModel?.({ signal });
          signal.throwIfAborted();
          writeJson(response, id, 200, catalog);
          return;
        }
        const payload = await readRequest(request);
        const { chat, toolNames } = translateRequest(payload, modelId, { localTools });
        await verifyModel?.({ signal });
        signal.throwIfAborted();

        if (payload.stream === true) {
          heartbeat = setInterval(() => {
            if (response.destroyed || response.writableNeedDrain) return;
            startStream(response, id);
            response.write(': heartbeat\n\n');
          }, HEARTBEAT_MS);
        }
        const generation = new AbortController();
        upstreamIdle = setTimeout(() => generation.abort(), UPSTREAM_IDLE_MS);
        const upstream = await fetchStark(`${upstreamBaseUrl}/chat/completions`, {
          method: 'POST',
          signal: AbortSignal.any([signal, generation.signal]),
          headers: {
            'Content-Type': 'application/json', Accept: 'text/event-stream', Authorization: `Bearer ${upstreamKey}`,
          },
          body: JSON.stringify(chat),
        });
        if (!upstream.ok) throw await upstreamHttpError(upstream);

        const emit = payload.stream === true ? (event) => writeEvent(response, id, event) : () => {};
        output = new ResponsesOutput({ model: modelId, emit, request: chat, toolNames });
        let done = false;
        let streamedBytes = 0;
        // The shared guard emits exactly one validated, canonical SSE frame per read.
        for await (const frame of upstream.body) {
          signal.throwIfAborted();
          upstreamIdle.refresh();
          streamedBytes += frame.byteLength;
          if (streamedBytes > MAX_STREAM_BYTES) throw upstreamError(502);
          const data = Buffer.from(frame).toString('utf8').slice(6, -2);
          if (data === '[DONE]') {
            done = true;
            break;
          }
          output.accept(JSON.parse(data));
          await waitForDrain(response, signal);
        }
        if (!done) throw upstreamError(502);
        signal.throwIfAborted();
        const result = output.finish();
        if (payload.stream === true) {
          response.setTimeout(WRITE_TIMEOUT_MS, () => response.destroy());
          response.end();
        } else writeJson(response, id, 200, result);
      } catch (cause) {
        if (response.destroyed || controller.signal.aborted) return;
        const error = cause instanceof ResponsesError ? cause : upstreamError(502);
        if (response.headersSent) {
          if (response.writableNeedDrain) {
            response.destroy();
            return;
          }
          if (output) output.fail(error);
          else writeEvent(response, id, { type: 'error', code: error.code, message: error.message, param: null, sequence_number: 0 });
          response.setTimeout(WRITE_TIMEOUT_MS, () => response.destroy());
          response.end();
        } else writeError(response, id, error);
      } finally {
        clearInterval(heartbeat);
        clearTimeout(upstreamIdle);
        response.removeListener('close', closed);
        controller.abort();
        if (admitted) active--;
      }
    });
  server.maxConnections = 32;
  return server;
}
