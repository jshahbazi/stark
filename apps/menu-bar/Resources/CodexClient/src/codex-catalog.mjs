export function createCodexCatalog({ id, contextWindow }, { localTools = false } = {}) {
  return {
    models: [{
      slug: id,
      display_name: `Stark · ${id}`,
      description: localTools ? 'The model running in Stark on this Mac, with Codex shell tools.' : 'The model running in Stark on this Mac.',
      base_instructions: 'You are a coding assistant. Use the available tools to inspect the workspace, make requested changes and verify them. Report the actual results.' +
        (localTools ? ' This provider offers Codex shell and input tools. If a task requires a plugin or connected app, tell the user it is unavailable through Stark.' : ''),
      supported_reasoning_levels: [],
      shell_type: 'unified_exec',
      visibility: 'list',
      supported_in_api: true,
      priority: 0,
      supports_reasoning_summary_parameter: false,
      default_reasoning_summary: 'none',
      support_verbosity: false,
      apply_patch_tool_type: null,
      truncation_policy: {
        mode: 'tokens',
        limit: Math.max(1, Math.min(4096, Math.floor(contextWindow / 8))),
      },
      context_window: contextWindow,
      max_context_window: contextWindow,
      auto_compact_token_limit: Math.max(1, Math.floor(contextWindow * 0.8)),
      experimental_supported_tools: [],
      input_modalities: ['text'],
      supports_search_tool: false,
      use_responses_lite: false,
      node_repl_disabled: true,
      tool_mode: 'direct',
    }],
  };
}
