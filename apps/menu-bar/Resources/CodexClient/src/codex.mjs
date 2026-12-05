import { once } from 'node:events';
import { writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { createCodexCatalog } from './codex-catalog.mjs';
import { ResponsesError } from './codex-responses.mjs';
import { createCodexServer } from './codex-server.mjs';
import { checkStarkModel, discoverStarkModel, PilotError, validateBaseUrl, validateKey } from './config.mjs';

async function main() {
  const { values } = parseArgs({
    options: {
      'base-url': { type: 'string' },
      model: { type: 'string' },
      port: { type: 'string' },
      'catalog-output': { type: 'string' },
      'local-tools': { type: 'boolean' },
      help: { type: 'boolean' },
    },
  });
  if (values.help) {
    process.stdout.write('Usage: node src/codex.mjs --base-url http://127.0.0.1:PORT/v1 --model MODEL_ID --port ADAPTER_PORT [--local-tools] [--catalog-output NEW_FILE]\nRequires separate STARK_API_KEY and STARK_CODEX_KEY environment variables.\n');
    return;
  }
  if (!values['base-url'] || !values.model || !/^[0-9]{1,5}$/.test(values.port ?? '') ||
      Number(values.port) < 1 || Number(values.port) > 65535) {
    throw new PilotError('invalid_arguments');
  }
  const upstreamBaseUrl = validateBaseUrl(values['base-url']);
  const upstreamKey = validateKey(process.env.STARK_API_KEY);
  const clientKey = validateKey(process.env.STARK_CODEX_KEY);
  if (clientKey === upstreamKey) throw new PilotError('credentials_must_be_distinct');
  const model = await discoverStarkModel(upstreamBaseUrl, values.model, upstreamKey);
  const localTools = values['local-tools'] === true;
  const catalog = createCodexCatalog(model, { localTools });
  const server = createCodexServer({
    upstreamBaseUrl, upstreamKey, clientKey, modelId: model.id, catalog, localTools,
    async verifyModel({ signal }) {
      try {
        await checkStarkModel(upstreamBaseUrl, model, upstreamKey, signal);
      } catch (error) {
        if (error instanceof PilotError && error.code === 'model_busy') {
          throw new ResponsesError(429, 'stark_busy', 'Stark is busy. Wait for it to become ready and retry.');
        }
        throw new ResponsesError(503, 'model_unavailable_or_changed',
          'The configured Stark model is unavailable or its configuration changed. Check Stark and restart the adapter.');
      }
    },
  });
  try {
    await once(server.listen(Number(values.port), '127.0.0.1'), 'listening');
  } catch {
    throw new PilotError('adapter_port_unavailable');
  }
  if (values['catalog-output']) {
    try {
      await writeFile(values['catalog-output'], `${JSON.stringify(catalog, null, 2)}\n`, { flag: 'wx', mode: 0o600 });
    } catch {
      server.close();
      throw new PilotError('catalog_not_created');
    }
  }
  process.stdout.write(`Stark Codex adapter listening at http://127.0.0.1:${Number(values.port)}/v1\n`);
}

try {
  await main();
} catch (error) {
  const code = error instanceof PilotError ? error.code : 'invalid_arguments_or_setup_failure';
  process.stderr.write(`Stark Codex setup failed (${code}). See the Codex setup guide in README.md.\n`);
  process.exitCode = 1;
}
