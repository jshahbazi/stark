import { createHash, randomUUID } from 'node:crypto';
import { parseJson } from './config.mjs';

const NAME = /^[A-Za-z0-9_-]{1,64}(?![\s\S])/;
const CALL_ID = /^[A-Za-z0-9_-]{1,128}(?![\s\S])/;
const MAX_TOOLS = 64;
const MAX_CALLS = 16;
const MAX_OUTPUT_BYTES = 4 * 1024 * 1024;
const CODEX_LOCAL_TOOLS = new Set(['exec_command', 'write_stdin', 'request_user_input']);
const CODEX_REASONING_EFFORTS = new Set(['minimal', 'low', 'medium', 'high', 'xhigh', 'max']);
const REQUEST_FIELDS = new Set([
  'model', 'instructions', 'input', 'stream', 'store', 'tools', 'tool_choice', 'parallel_tool_calls',
  'max_output_tokens', 'temperature', 'top_p', 'include', 'prompt_cache_key', 'reasoning', 'text',
  'previous_response_id', 'conversation', 'background', 'service_tier', 'client_metadata',
]);

export class ResponsesError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

const record = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const string = (value) => typeof value === 'string' && value.isWellFormed();
const matches = (pattern, value) => typeof value === 'string' && pattern.test(value);
const bad = (message) => { throw new ResponsesError(400, 'invalid_request', message); };
const unsupported = (message) => { throw new ResponsesError(400, 'unsupported_parameter', message); };
const upstreamError = () => { throw new ResponsesError(502, 'invalid_upstream_response', 'Stark returned an invalid completion.'); };

function objectArguments(value) {
  if (!string(value) || Buffer.byteLength(value) > MAX_OUTPUT_BYTES) return false;
  try {
    return record(parseJson(Buffer.from(value), 'invalid_arguments'));
  } catch {
    return false;
  }
}

function contentText(content, partType) {
  if (string(content)) return content;
  if (!Array.isArray(content) || content.some((part) => !record(part) || part.type !== partType || !string(part.text))) {
    unsupported('Stark Codex accepts text message and tool-result content.');
  }
  return content.map((part) => part.text).join('');
}

function registerToolName(toolNames, name, namespace) {
  if (!matches(NAME, name) || (namespace != null && !matches(NAME, namespace))) bad('Invalid function name or namespace.');
  const qualified = namespace == null ? name : namespace + '__' + name;
  const alias = qualified.length <= 64 ? qualified : qualified.slice(0, 39) + '_' +
    createHash('sha256').update(JSON.stringify([namespace, name])).digest('hex').slice(0, 24);
  const existing = toolNames.get(alias);
  if (existing && (existing.name !== name || existing.namespace !== namespace)) bad('Function names collide after translation.');
  toolNames.set(alias, { name, ...(namespace != null && { namespace }) });
  return alias;
}

function chatMessages(instructions, input, toolNames) {
  const messages = [];
  if (instructions != null) {
    if (!string(instructions)) bad('instructions must be text.');
    if (instructions) messages.push({ role: 'system', content: instructions });
  }
  if (string(input)) {
    messages.push({ role: 'user', content: input });
    return messages;
  }
  if (!Array.isArray(input)) bad('input must be text or an array of input items.');

  const pending = new Map();
  const seen = new Set();
  for (const item of input) {
    if (!record(item)) bad('Each input item must be an object.');
    if (item.encrypted_content != null ||
        (item.encrypted_function_args != null &&
          (!Array.isArray(item.encrypted_function_args) || item.encrypted_function_args.length))) {
      unsupported('Encrypted input items are unavailable on this provider.');
    }
    const type = item.type ?? 'message';
    if (type === 'function_call') {
      if (!matches(CALL_ID, item.call_id) || seen.has(item.call_id) || !objectArguments(item.arguments)) {
        bad('Function calls require unique call IDs, a function name and JSON object arguments.');
      }
      const name = registerToolName(toolNames, item.name, item.namespace ?? undefined);
      let assistant = messages.at(-1);
      if (assistant?.role !== 'assistant') {
        if (pending.size) bad('Return every outstanding tool result before continuing.');
        assistant = { role: 'assistant', content: null };
        messages.push(assistant);
      }
      assistant.tool_calls ??= [];
      if (assistant.tool_calls.length >= MAX_CALLS) bad('Too many parallel function calls.');
      assistant.tool_calls.push({
        id: item.call_id, type: 'function', function: { name, arguments: item.arguments },
      });
      seen.add(item.call_id);
      pending.set(item.call_id, { name: item.name, namespace: item.namespace });
    } else if (type === 'function_call_output') {
      const call = pending.get(item.call_id);
      if (!call || (item.name != null && call.name !== item.name) ||
          (item.namespace != null && call.namespace !== item.namespace)) {
        bad('Function results require a matching outstanding call ID.');
      }
      pending.delete(item.call_id);
      messages.push({ role: 'tool', tool_call_id: item.call_id, content: contentText(item.output, 'input_text') });
    } else if (type === 'message') {
      if (pending.size) bad('Return every outstanding tool result before continuing.');
      if (!['developer', 'system', 'user', 'assistant'].includes(item.role)) bad('Unsupported message role.');
      const role = item.role === 'developer' ? 'system' : item.role;
      messages.push({ role, content: contentText(item.content, role === 'assistant' ? 'output_text' : 'input_text') });
    } else {
      unsupported('Unsupported Responses input item type.');
    }
  }
  if (pending.size) bad('Return every outstanding tool result before continuing.');
  if (!messages.length) bad('At least one message is required.');
  return messages;
}

function chatTools(tools, toolNames) {
  if (!Array.isArray(tools) || tools.length > MAX_TOOLS) bad('tools must be an array of at most 64 functions.');
  const result = [];
  const used = new Set();
  function add(tool, namespace, descriptionPrefix) {
    if (result.length >= MAX_TOOLS) bad('Too many function definitions across namespaces.');
    if (!record(tool) || tool.type !== 'function') unsupported('Only function tools are supported.');
    if (Object.keys(tool).some((key) => !['type', 'name', 'description', 'parameters', 'strict'].includes(key))) {
      unsupported('Unsupported function tool fields.');
    }
    const { name, description, parameters, strict } = tool;
    if (strict != null && strict !== false) unsupported('Strict function schemas are unavailable.');
    const alias = registerToolName(toolNames, name, namespace);
    if (used.has(alias)) bad('Function names must be unique within their namespace.');
    if (description != null && !string(description)) bad('Function description must be text.');
    if (parameters != null && (!record(parameters) || (parameters.type ?? 'object') !== 'object')) {
      bad('Function parameters must describe an object.');
    }
    used.add(alias);
    const hint = [descriptionPrefix, description].filter(Boolean).join('\n\n');
    result.push({
      type: 'function',
      function: {
        name: alias, ...(hint && { description: hint }), ...(parameters != null && { parameters }),
      },
    });
  }
  for (const tool of tools) {
    if (tool?.type !== 'namespace') {
      add(tool);
      continue;
    }
    if (!record(tool) || !matches(NAME, tool.name) || !Array.isArray(tool.tools) ||
        tool.tools.length > MAX_TOOLS || (tool.description != null && !string(tool.description)) ||
        Object.keys(tool).some((key) => !['type', 'name', 'description', 'tools'].includes(key))) {
      bad('Invalid function namespace.');
    }
    for (const member of tool.tools) add(member, tool.name, tool.description);
  }
  return result;
}

function chatToolChoice(choice, tools, toolNames) {
  if (choice == null || choice === 'auto') return tools.length ? 'auto' : 'none';
  if (choice === 'none' || (choice === 'required' && tools.length)) return choice;
  if (record(choice) && choice.type === 'function' &&
      Object.keys(choice).every((key) => ['type', 'name', 'namespace'].includes(key))) {
    const alias = registerToolName(toolNames, choice.name, choice.namespace ?? undefined);
    if (tools.some(({ function: definition }) => definition.name === alias)) {
      return { type: 'function', function: { name: alias } };
    }
  }
  unsupported('tool_choice must select an available function or use auto, none or required.');
}

export function translateRequest(payload, modelId, { localTools = false } = {}) {
  if (!record(payload)) bad('Request body must be an object.');
  if (Object.keys(payload).some((key) => !REQUEST_FIELDS.has(key))) unsupported('Unsupported Responses request fields.');
  if (payload.model !== modelId) throw new ResponsesError(404, 'model_not_found', 'Select the configured Stark model.');
  if (payload.store != null && payload.store !== false || payload.previous_response_id != null ||
      payload.conversation != null || payload.background != null && payload.background !== false) {
    unsupported('Stark accepts stateless foreground requests with the complete conversation in input.');
  }
  if (payload.stream !== undefined && typeof payload.stream !== 'boolean') bad('stream must be a boolean.');
  if (payload.parallel_tool_calls !== undefined && typeof payload.parallel_tool_calls !== 'boolean') {
    bad('parallel_tool_calls must be a boolean.');
  }
  const effort = payload.reasoning?.effort;
  if (payload.reasoning != null && (!record(payload.reasoning) ||
      Object.keys(payload.reasoning).some((key) => !['effort', 'summary'].includes(key)) ||
      (![undefined, null, 'none'].includes(effort) && !(localTools && CODEX_REASONING_EFFORTS.has(effort))) ||
      ![undefined, null, 'none'].includes(payload.reasoning.summary))) {
    unsupported('Reasoning controls and reasoning replay are unavailable on this provider.');
  }
  if (payload.text != null && (!record(payload.text) ||
      Object.keys(payload.text).some((key) => !['format', 'verbosity'].includes(key)) ||
      payload.text.verbosity != null || (payload.text.format != null &&
        (!record(payload.text.format) || payload.text.format.type !== 'text' ||
          Object.keys(payload.text.format).length !== 1)))) {
    unsupported('Only plain text output is supported.');
  }
  // The Codex client may include cache affinity and request encrypted reasoning
  // metadata by default. No reasoning items are generated, stored or replayed.
  if (payload.prompt_cache_key != null && !string(payload.prompt_cache_key)) bad('Invalid prompt cache key.');
  // Codex sends trace/client metadata. It has no effect on local inference or cache scope.
  if (payload.client_metadata != null && (!record(payload.client_metadata) ||
      !Object.values(payload.client_metadata).every(string))) bad('Invalid client metadata.');
  if (payload.include != null && (!Array.isArray(payload.include) ||
      payload.include.some((entry) => entry !== 'reasoning.encrypted_content'))) {
    unsupported('Unsupported Responses include values.');
  }
  if (![undefined, null, 'auto', 'default'].includes(payload.service_tier)) unsupported('Service tiers are unavailable.');
  const toolNames = new Map();
  const offeredTools = payload.tools === undefined ? [] : payload.tools;
  if (!Array.isArray(offeredTools)) bad('tools must be an array.');
  // Codex can inherit a cloud reasoning preference and advertise every enabled
  // plugin even when the local catalog only promises the shell tool set. The
  // opt-in local profile keeps the Stark model's normal thinking policy.
  const tools = chatTools(localTools
    ? offeredTools.filter((tool) => tool?.type === 'function' && CODEX_LOCAL_TOOLS.has(tool.name))
    : offeredTools, toolNames);
  const chat = {
    model: modelId,
    messages: chatMessages(payload.instructions, payload.input, toolNames),
    tools,
    tool_choice: chatToolChoice(payload.tool_choice, tools, toolNames),
    parallel_tool_calls: payload.parallel_tool_calls ?? true,
    ...(payload.max_output_tokens != null && { max_completion_tokens: payload.max_output_tokens }),
    ...(payload.temperature != null && { temperature: payload.temperature }),
    ...(payload.top_p != null && { top_p: payload.top_p }),
    stream: true,
    stream_options: { include_usage: true },
    store: false,
  };
  return { chat, toolNames };
}

const identifier = (prefix) => prefix + randomUUID().replaceAll('-', '');

// Receives chunks admitted by the Stark stream guard. Text streams immediately.
// Function calls wait for the verified finish reason, usage and final sentinel.
export class ResponsesOutput {
  constructor({ model, emit, request, toolNames }) {
    this.model = model;
    this.emit = emit;
    this.id = identifier('resp_');
    this.createdAt = Math.floor(Date.now() / 1000);
    this.sequence = 0;
    this.bytes = 0;
    this.text = [];
    this.messageId = null;
    this.calls = [];
    this.usage = null;
    this.reason = null;
    this.request = request;
    this.toolNames = toolNames;
    this.terminal = false;
  }

  event(type, fields) {
    this.emit({ type, sequence_number: this.sequence++, ...fields });
  }

  response(status, output = []) {
    return {
      id: this.id, object: 'response', created_at: this.createdAt, model: this.model, status, output,
      error: null, incomplete_details: status === 'incomplete' ? { reason: 'max_output_tokens' } : null,
      usage: this.usage, parallel_tool_calls: this.request.parallel_tool_calls, store: false,
      tools: [], tool_choice: 'auto', text: { format: { type: 'text' } },
    };
  }

  start() {
    if (this.sequence > 0) return;
    this.event('response.created', { response: this.response('in_progress') });
    this.event('response.in_progress', { response: this.response('in_progress') });
  }

  size(value) {
    this.bytes += Buffer.byteLength(value);
    if (this.bytes > MAX_OUTPUT_BYTES) {
      throw new ResponsesError(502, 'output_too_large', 'The completion exceeds the adapter output budget.');
    }
  }

  message(status, content) {
    return { type: 'message', role: 'assistant', id: this.messageId, status, content };
  }

  textPart(text) {
    return { type: 'output_text', text, annotations: [], logprobs: [] };
  }

  acceptText(text) {
    if (!string(text) || this.calls.length) upstreamError();
    if (!text) return;
    this.size(text);
    this.text.push(text);
    if (this.messageId === null) {
      this.messageId = identifier('msg_');
      this.event('response.output_item.added', { output_index: 0, item: this.message('in_progress', []) });
      this.event('response.content_part.added', {
        item_id: this.messageId, output_index: 0, content_index: 0, part: this.textPart(''),
      });
    }
    this.event('response.output_text.delta', {
      item_id: this.messageId, output_index: 0, content_index: 0, delta: text, logprobs: [],
    });
  }

  acceptCall(call) {
    // Stark's Chat Completions endpoint emits each validated call in one terminal delta.
    if (!record(call) || call.type !== 'function' || call.index !== this.calls.length ||
        call.index >= MAX_CALLS || !matches(CALL_ID, call.id) || !record(call.function) ||
        !matches(NAME, call.function.name) || !objectArguments(call.function.arguments)) upstreamError();
    this.size(call.function.arguments);
    this.calls.push({
      alias: call.function.name,
      item: {
        type: 'function_call', id: identifier('fc_'), call_id: call.id, status: 'completed',
        ...this.toolNames.get(call.function.name), arguments: call.function.arguments,
      },
    });
  }

  accept(chunk) {
    this.start();
    const choice = chunk.choices[0];
    if (choice) {
      if (choice.delta.content != null) this.acceptText(choice.delta.content);
      if (choice.delta.tool_calls != null) {
        if (!Array.isArray(choice.delta.tool_calls)) upstreamError();
        choice.delta.tool_calls.forEach((call) => this.acceptCall(call));
      }
      this.reason = choice.finish_reason;
    }
    if (chunk.usage != null) {
      const { prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details } = chunk.usage;
      this.usage = {
        input_tokens: prompt_tokens, output_tokens: completion_tokens, total_tokens,
        ...(prompt_tokens_details?.cached_tokens !== undefined &&
          { input_tokens_details: { cached_tokens: prompt_tokens_details.cached_tokens } }),
      };
    }
  }

  validateCalls() {
    const { messages, tools, tool_choice, parallel_tool_calls } = this.request;
    const ids = new Set(messages.flatMap((message) => (message.tool_calls ?? []).map((call) => call.id)));
    const names = new Set(tools.map(({ function: definition }) => definition.name));
    if ((this.reason === 'tool_calls') !== (this.calls.length > 0) ||
        (!parallel_tool_calls && this.calls.length > 1) ||
        (tool_choice === 'none' && this.calls.length) ||
        (this.reason === 'stop' && (tool_choice === 'required' || record(tool_choice)))) upstreamError();
    for (const { alias, item } of this.calls) {
      if (ids.has(item.call_id) || !names.has(alias) || (record(tool_choice) && alias !== tool_choice.function.name)) {
        upstreamError();
      }
      ids.add(item.call_id);
    }
  }

  finish() {
    if (this.terminal || !this.usage || !['stop', 'length', 'tool_calls'].includes(this.reason)) upstreamError();
    this.validateCalls();
    this.start();
    const status = this.reason === 'length' ? 'incomplete' : 'completed';
    const output = [];
    if (this.messageId !== null) {
      const text = this.text.join('');
      const part = this.textPart(text);
      const item = this.message(status, [part]);
      const indices = { item_id: this.messageId, output_index: 0, content_index: 0 };
      this.event('response.output_text.done', { ...indices, text, logprobs: [] });
      this.event('response.content_part.done', { ...indices, part });
      this.event('response.output_item.done', { output_index: 0, item });
      output.push(item);
    }
    for (const { item } of this.calls) {
      const output_index = output.length;
      const indices = { item_id: item.id, output_index };
      this.event('response.output_item.added', { output_index, item: { ...item, status: 'in_progress', arguments: '' } });
      this.event('response.function_call_arguments.delta', { ...indices, delta: item.arguments });
      this.event('response.function_call_arguments.done', { ...indices, arguments: item.arguments });
      this.event('response.output_item.done', { output_index, item });
      output.push(item);
    }
    const response = this.response(status, output);
    this.event('response.' + status, { response });
    this.terminal = true;
    return response;
  }

  fail(error) {
    if (this.terminal) return;
    this.terminal = true;
    this.event('error', { code: error.code, message: error.message, param: null });
  }
}
