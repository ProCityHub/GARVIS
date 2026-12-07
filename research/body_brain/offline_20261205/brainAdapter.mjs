/** BASE44_001 restricted offline prototype. Architect: Adrien D. Thomas. */
export async function think(envelope, localEvaluator = null) {
  const requestId = typeof envelope?.request_id === 'string' ? envelope.request_id : null;
  const reply = (status, reason, output = null) => ({
    status, brain: 'ABSENT', request_id: requestId, output, reason,
    external_action_allowed: false, empirical_status: 'NOT_EVALUATED'
  });
  if (!requestId || requestId.length > 128) return reply('INVALID_REQUEST', 'Invalid request ID.');
  if (envelope.requested_capability !== 'double_slit_evaluation') {
    return reply('NOT_IMPLEMENTED', 'Capability not connected.');
  }
  if (typeof localEvaluator !== 'function') return reply('NOT_IMPLEMENTED', 'No local evaluator installed.');
  const { O, A, B } = envelope.model_inputs ?? {};
  if (![O, A, B].every(v => typeof v === 'number' && Number.isFinite(v) && v > 0) || O > 1) {
    return reply('INVALID_REQUEST', 'Explicit positive model inputs required; O must not exceed one.');
  }
  try {
    const result = await localEvaluator(Object.freeze({ O, A, B }));
    const { qm_visibility, phi_visibility } = result ?? {};
    if (![qm_visibility, phi_visibility].every(v => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1)) {
      return reply('INVALID_RESULT', 'Invalid model output.');
    }
    return reply('MODEL_ONLY', 'Offline prototype; no empirical verification.', { qm_visibility, phi_visibility });
  } catch {
    return reply('UNAVAILABLE', 'Local evaluator failed.');
  }
}
