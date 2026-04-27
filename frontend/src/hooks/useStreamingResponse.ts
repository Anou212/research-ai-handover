// This program has been developed by students from the bachelor Computer Science at Utrecht
// University within the Software Project course.
// © Copyright Utrecht University (Department of Information and Computing Sciences)

import { useState, useRef, useEffect, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import toast from 'react-hot-toast';
import type { EntityRef } from '../types/types';

const API_BASE = import.meta.env.VITE_API_URL || '/api';

export type Turn = {
  id: string;
  promptType: string;
  promptLabel: string;
  text: string;
  summaryText: string;
  phase: 'full' | 'summary';
  isStreaming: boolean;
  errored?: boolean;
};

/**
 * Shared SSE stream reader for `/pipeline` streaming endpoints.
 *
 * Assumptions:
 * - The backend streams "SSE-like" lines in the form `data: <json>` (and `data: [DONE]` at the end).
 * - Each parsed payload may contain either `token`, `debug`, `error`, or `phase_change`.
 *
 * This helper never rethrows errors to callers; it reports failures via
 * `onError` and always finishes through `onComplete`, including aborts.
 */
const streamSSE = async (
  url: string,
  body: Record<string, unknown>,
  onChunk: (chunk: string) => void,
  onComplete: () => void,
  onError: (message: string) => void,
  onDebug?: (info: Record<string, unknown>) => void,
  abortSignal?: AbortSignal,
  onPhaseChange?: () => void,
) => {
  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: abortSignal,
    });

    if (!resp.ok || !resp.body) {
      onError(`${resp.status} ${resp.statusText}`);
      onComplete();
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() ?? '';
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6);
        if (payload === '[DONE]') break;
        try {
          const data = JSON.parse(payload);
          if (data.debug && onDebug) { onDebug(data.debug); continue; }
          if (data.error) { onError(data.error); break; }
          if (data.phase_change && onPhaseChange) { onPhaseChange(); continue; }
          if (data.token) onChunk(data.token);
        } catch {
          // Skip malformed payload chunks.
        }
      }
    }
    onComplete();
  } catch (error) {
    if (abortSignal?.aborted) {
      onComplete();
      return;
    }
    onError(error instanceof Error ? error.message : 'Unknown error');
    onComplete();
  }
};

/**
 * Manages streaming generation turns for the right-panel pipeline UI.
 *
 * @param entity Active entity context for prompt generation; changing it resets
 * turn history and aborts any in-flight stream.
 * @returns Turn history, stream state, debug payload, and pipeline/stop handlers.
 */
export function useStreamingResponse(entity: EntityRef | null) {
  const { t, i18n } = useTranslation();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [debugInfo, setDebugInfo] = useState<Record<string, unknown> | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const isGenerating = turns.length > 0 && turns[turns.length - 1].isStreaming;

  // Append text to a specific turn, identified by its id.
  const appendToTurn = useCallback((turnId: string, chunk: string) => {
    setTurns((prev) =>
      prev.map((turn) => {
        if (turn.id !== turnId) return turn;
        if (turn.phase === 'summary') {
          return { ...turn, summaryText: turn.summaryText + chunk };
        }
        return { ...turn, text: turn.text + chunk };
      }),
    );
  }, []);

  const setTurnPhase = useCallback((turnId: string, phase: Turn['phase']) => {
    setTurns((prev) =>
      prev.map((turn) => (turn.id === turnId ? { ...turn, phase } : turn)),
    );
  }, []);

  // Mark a specific turn as finished streaming (optionally flagging an error).
  const finishTurn = useCallback((turnId: string, errored = false) => {
    setTurns((prev) =>
      prev.map((turn) =>
        turn.id === turnId
          ? { ...turn, isStreaming: false, errored: errored || turn.errored }
          : turn,
      ),
    );
  }, []);

  // When switching entities, clear the history because it is tied to the previous entity.
  useEffect(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setTurns([]);
    setDebugInfo(null);
  }, [entity?.id, entity?.type]);

  const handlePipeline = useCallback(
    (promptType: string, promptLabel: string) => {
      if (isGenerating || !entity) return;

      const turnId =
        typeof crypto !== 'undefined' && 'randomUUID' in crypto
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random()}`;

      setDebugInfo(null);
      setTurns((prev) => [
        ...prev,
        {
          id: turnId,
          promptType,
          promptLabel,
          text: '',
          summaryText: '',
          phase: 'full',
          isStreaming: true,
        },
      ]);

      const controller = new AbortController();
      abortControllerRef.current = controller;

      streamSSE(
        `${API_BASE}/pipeline/${promptType}`,
        {
          entity: {
            id: entity.id,
            type: entity.type,
            label: entity.label,
          },
          language: i18n.language,
        },
        (chunk) => appendToTurn(turnId, chunk),
        () => finishTurn(turnId),
        () => {
          toast.error(t('errors.generationFailed'));
          finishTurn(turnId, true);
        },
        setDebugInfo,
        controller.signal,
        () => setTurnPhase(turnId, 'summary'),
      );
    },
    [isGenerating, entity, i18n.language, t, appendToTurn, finishTurn, setTurnPhase],
  );

  const handleStop = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setTurns((prev) =>
      prev.map((turn, idx) =>
        idx === prev.length - 1 && turn.isStreaming ? { ...turn, isStreaming: false } : turn,
      ),
    );
  }, []);

  return {
    turns,
    isGenerating,
    debugInfo,
    handlePipeline,
    handleStop,
  };
}
