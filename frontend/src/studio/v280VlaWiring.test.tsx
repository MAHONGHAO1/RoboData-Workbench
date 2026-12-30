import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { QueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { jsonResp, makeMockSession } from '../__tests__/testFixtures';
import { studioApi } from './api';
import { RelabelModal } from './components/RelabelModal';
import { StepExportAdvancedOptions } from './components/StepExportAdvancedOptions';
import { StepExportPage } from './components/StepExportPage';
import { hasActiveTransformSpec, TransformToolboxPanel } from './components/TransformToolboxPanel';
import { VlmAssistantModal } from './components/VlmAssistantModal';
import { buildInverseUndoEntry, mergeOptimisticRecipePatch } from './curationRecipeHelpers';
import { I18nProvider } from './i18n';
import { translateBackendText, translateIssueMessage } from './i18n_messages';
import { getPlainRuleLabel } from './qualityRules';
import type { ExportFormatOption, LanguageQcSummary, StudioIssue, TransformSpec } from './types';
import { useCurationBatchActions } from './useCurationBatchActions';

function makeLanguageQc(): LanguageQcSummary {
  return {
    unique_task_count: 2,
    missing_or_placeholder_episodes: [9],
    phrasing_clusters: [
      {
        normalized_key: 'pick up red mug',
        canonical_task: 'pick up the red mug',
        variants: [
          { task: 'pick up the red mug', count: 6, is_canonical: true },
          { task: 'Pick up red mug!', count: 2, is_canonical: false },
        ],
        episode_count: 8,
        affected_episodes: [2, 5],
      },
    ],
    suggested_overrides: { '2': 'pick up the red mug', '5': 'pick up the red mug' },
    imbalance_info: null,
    task_counts: { 'pick up the red mug': 6, 'Pick up red mug!': 2 },
    issues: [],
  };
}

describe('v2.8 VLA Upgrade Frontend Wiring (Orientation, No-Op Pruning, Language QC, VLM Conflict)', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it('TransformToolboxPanel selects image_orientation and detects active orientation transforms', () => {
    expect(hasActiveTransformSpec({ image_orientation: 'none' })).toBe(false);
    expect(hasActiveTransformSpec({ image_orientation: 'rotate_180' })).toBe(true);
    expect(hasActiveTransformSpec({ camera_orientations: { agentview: 'flip_h' } })).toBe(true);

    const observed: TransformSpec[] = [];
    function Harness() {
      const [fmt, setFmt] = useState<ExportFormatOption>('lerobot_v3');
      const [tr, setTr] = useState<TransformSpec>({ image_orientation: 'none' });
      return (
        <I18nProvider>
          <TransformToolboxPanel
            exportFormat={fmt}
            onExportFormatChange={setFmt}
            transforms={tr}
            onTransformsChange={(next) => {
              observed.push(next);
              setTr(next);
            }}
            sourceFps={20}
          />
        </I18nProvider>
      );
    }

    render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: /后处理变换工具箱/ }));

    const orientSelect = screen.getByLabelText('图像方向矫正') as HTMLSelectElement;
    expect(orientSelect.value).toBe('none');

    fireEvent.change(orientSelect, { target: { value: 'rotate_180' } });
    expect(orientSelect.value).toBe('rotate_180');
    expect(screen.getByText('已启用')).toBeInTheDocument();

    fireEvent.change(orientSelect, { target: { value: 'flip_h' } });
    fireEvent.change(orientSelect, { target: { value: 'flip_v' } });
    expect(observed.map((t) => t.image_orientation)).toEqual(['rotate_180', 'flip_h', 'flip_v']);
  });

  it('StepExportAdvancedOptions & StepExportPage expose opt-in no-op pruning and switch export to physical mode', async () => {
    const onToggle = vi.fn().mockResolvedValue(undefined);
    const { rerender, unmount } = render(
      <I18nProvider>
        <StepExportAdvancedOptions
          advancedOpen={true}
          onToggleOpen={vi.fn()}
          requiresPhysical={false}
          mode="logical"
          onModeChange={vi.fn()}
          exportFormat="lerobot_v3"
          onExportFormatChange={vi.fn()}
          transforms={{}}
          onTransformsChange={vi.fn()}
          sourceFps={20}
          accelMode="auto"
          onAccelModeChange={vi.fn()}
          minFrames="16"
          onMinFramesChange={vi.fn()}
          skipShort={true}
          onSkipShortChange={vi.fn()}
          valRatio="0"
          onValRatioChange={vi.fn()}
          hasSegments={false}
          subtaskMode="split_episodes"
          onSubtaskModeChange={vi.fn()}
          lerobotEditCommand="lerobot-edit-dataset"
          copiedCli={false}
          onCopyCli={vi.fn()}
          pruneNoopsEnabled={false}
          midNoopEpisodesCount={2}
          midNoopFramesCount={45}
          onTogglePruneNoops={onToggle}
        />
      </I18nProvider>,
    );

    expect(screen.getByText('2 条 / 45 帧')).toBeInTheDocument();
    expect(screen.getByText(/默认不包含在一键自动清洗中/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '启用中段空操作剔除' }));
    expect(onToggle).toHaveBeenCalledWith(true);

    rerender(
      <I18nProvider>
        <StepExportAdvancedOptions
          advancedOpen={true}
          onToggleOpen={vi.fn()}
          requiresPhysical={true}
          mode="physical"
          onModeChange={vi.fn()}
          exportFormat="lerobot_v3"
          onExportFormatChange={vi.fn()}
          transforms={{}}
          onTransformsChange={vi.fn()}
          sourceFps={20}
          accelMode="auto"
          onAccelModeChange={vi.fn()}
          minFrames="16"
          onMinFramesChange={vi.fn()}
          skipShort={true}
          onSkipShortChange={vi.fn()}
          valRatio="0"
          onValRatioChange={vi.fn()}
          hasSegments={false}
          subtaskMode="split_episodes"
          onSubtaskModeChange={vi.fn()}
          lerobotEditCommand="lerobot-edit-dataset"
          copiedCli={false}
          onCopyCli={vi.fn()}
          pruneNoopsEnabled={true}
          midNoopEpisodesCount={2}
          midNoopFramesCount={45}
          onTogglePruneNoops={onToggle}
        />
      </I18nProvider>,
    );
    expect(screen.getByText('已启用')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '关闭空操作剔除' }));
    expect(onToggle).toHaveBeenCalledWith(false);
    unmount();

    // StepExportPage forces physical mode when recipe.prune_noops is active
    const session = makeMockSession();
    session.recipe.prune_noops = { '1': true };
    session.episodes[0].metrics.mid_noop_count = 18;
    const onExport = vi.fn().mockResolvedValue({
      output_dir: '/out',
      mode: 'physical',
      elapsed_ms: 100,
      episodes_exported: 3,
      frames_exported: 200,
      video_link_modes: ['reencode'],
      summary: session.summary,
    });
    render(
      <I18nProvider>
        <StepExportPage
          session={session}
          defaultExportRoot="/exports"
          exportResult={null}
          onExport={onExport}
          onTogglePruneNoops={onToggle}
          onResetAll={vi.fn()}
          onOpenExportedDataset={vi.fn()}
          onBack={vi.fn()}
        />
      </I18nProvider>,
    );
    fireEvent.click(screen.getByRole('button', { name: '更多高级设置' }));
    expect(screen.getByRole('button', { name: '极速硬链接' })).toBeDisabled();

    // curationRecipeHelpers round-trip prune_noops
    const inverse = buildInverseUndoEntry({ prune_noops: { '1': true } }, makeMockSession().recipe, 7);
    expect(inverse.prune_noops).toEqual({ '1': null });
    const merged = mergeOptimisticRecipePatch(makeMockSession().recipe, { prune_noops: { '1': true } });
    expect(merged.prune_noops).toEqual({ '1': true });
    const cleared = mergeOptimisticRecipePatch(merged, { prune_noops: { '1': null } });
    expect(cleared.prune_noops).toEqual({});
  });

  it('RelabelModal renders Language QC phrasing clusters banner and triggers 1-click unify', async () => {
    const onUnify = vi.fn().mockResolvedValue(undefined);
    const onOpenChange = vi.fn();

    render(
      <I18nProvider>
        <RelabelModal
          open={true}
          onOpenChange={onOpenChange}
          keptCount={8}
          languageQc={makeLanguageQc()}
          onApply={vi.fn().mockResolvedValue(undefined)}
          onUnifyPhrasings={onUnify}
        />
      </I18nProvider>,
    );

    expect(screen.getByText(/发现 1 组同义任务措辞不统一（可规范 2 条轨迹）/)).toBeInTheDocument();
    expect(screen.getByText('pick up the red mug')).toBeInTheDocument();
    expect(screen.getByText(/另有 1 条轨迹的任务指令缺失或为通用占位符/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '一键统一措辞' }));
    await waitFor(() => {
      expect(onUnify).toHaveBeenCalledTimes(1);
      expect(onOpenChange).toHaveBeenCalledWith(false);
    });
  });

  it('VlmAssistantModal runs task-video conflict check and renders offline_skipped and VLM conflict/consistent states', async () => {
    const session = makeMockSession();
    let callCount = 0;
    const calledBodies: Array<{ url: string; body: unknown }> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        calledBodies.push({ url, body: init?.body ? JSON.parse(String(init.body)) : null });
        if (url.includes('/vlm/task-conflict')) {
          callCount += 1;
          if (callCount === 1) {
            return jsonResp({
              available: false,
              conflict: false,
              confidence: 0.0,
              observed_action: '',
              reason: 'VLM 未配置，已跳过图文语义冲突检查',
              mode: 'offline_skipped',
            });
          }
          if (callCount === 2) {
            return jsonResp({
              available: true,
              conflict: true,
              confidence: 0.91,
              observed_action: 'arm moves away from bowl without grasping',
              reason: 'Observed trajectory ignores the target mug',
              mode: 'vlm',
              model: 'qwen2.5-vl',
              sampled_frames: [0, 40, 80],
            });
          }
          return jsonResp({
            available: true,
            conflict: false,
            confidence: 0.95,
            observed_action: 'gripper picks up red mug and places on tray',
            reason: 'VLM 确认画面动作与任务指令一致',
            mode: 'vlm',
            model: 'qwen2.5-vl',
            sampled_frames: [0, 45, 89],
          });
        }
        return jsonResp({});
      }),
    );

    render(
      <I18nProvider>
        <VlmAssistantModal
          open={true}
          onOpenChange={vi.fn()}
          session={session}
          selectedEp={1}
          vlmEnabled={false}
          onJumpToEpisodeFrame={vi.fn()}
          onApplySegments={vi.fn().mockResolvedValue(undefined)}
          onOpenSettingsClick={vi.fn()}
        />
      </I18nProvider>,
    );

    const btn = screen.getByRole('button', { name: '检查图文冲突' });

    // 1. Offline skipped
    fireEvent.click(btn);
    expect(await screen.findByText('已跳过 · 离线模式')).toBeInTheDocument();
    expect(screen.getByText('VLM 未配置，已跳过图文语义冲突检查')).toBeInTheDocument();

    // 2. Conflict detected
    fireEvent.click(btn);
    expect(await screen.findByText('图文冲突 (91%)')).toBeInTheDocument();
    expect(screen.getByText('arm moves away from bowl without grasping')).toBeInTheDocument();
    expect(screen.getByText(/#0, #40, #80/)).toBeInTheDocument();

    // 3. Consistent
    fireEvent.click(btn);
    expect(await screen.findByText('图文一致 (95%)')).toBeInTheDocument();
    expect(calledBodies[0]).toEqual({
      url: `/api/studio/sessions/${session.session_id}/vlm/task-conflict`,
      body: { episode_index: 1, camera: null },
    });
  });

  it('studioApi routes image_orientation to export-advanced, sends new batch actions, and translates v2.8 rules in EN', async () => {
    const calls: Array<{ url: string; body: unknown }> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        calls.push({ url: String(input), body: init?.body ? JSON.parse(String(init.body)) : null });
        return jsonResp({ ok: true });
      }),
    );

    await studioApi.exportDataset('s1', {
      mode: 'physical',
      export_format: 'lerobot_v3',
      transforms: { image_orientation: 'rotate_180' },
    });
    await studioApi.batchAction('s1', { action: 'adopt_noop_pruning' });
    await studioApi.batchAction('s1', { action: 'clear_noop_pruning' });
    await studioApi.batchAction('s1', { action: 'unify_task_phrasings' });
    await studioApi.vlmCheckTaskConflict('s1', 3, 'agentview_rgb');

    expect(calls[0].url).toBe('/api/studio/sessions/s1/export-advanced');
    expect(calls[1].body).toEqual({ action: 'adopt_noop_pruning' });
    expect(calls[2].body).toEqual({ action: 'clear_noop_pruning' });
    expect(calls[3].body).toEqual({ action: 'unify_task_phrasings' });
    expect(calls[4]).toEqual({
      url: '/api/studio/sessions/s1/vlm/task-conflict',
      body: { episode_index: 3, camera: 'agentview_rgb' },
    });

    expect(getPlainRuleLabel('mid_noop_frames', undefined, 'en')).toBe('Mid-episode no-op pause');
    expect(getPlainRuleLabel('task_phrasing_inconsistent', undefined, 'en')).toBe('Inconsistent task phrasing');
    expect(translateBackendText('VLM 未配置，已跳过图文语义冲突检查', 'en')).toMatch(/not configured/i);
    const issue: StudioIssue = {
      rule: 'mid_noop_frames',
      label: '轨迹中段空操作停顿',
      severity: 'warning',
      message: '轨迹中段存在 24 帧空操作停顿',
      frame_index: null,
      timestamp: null,
      evidence: { dropped_count: 24, mid_noop_ratio: 0.15 },
    };
    expect(translateIssueMessage(issue, 'en')).toBe('Mid-episode no-op pause (24 frames, 15.0%)');
  });

  it('useCurationBatchActions wires adopt_noop_pruning, clear_noop_pruning, and unify_task_phrasings', async () => {
    const baseSession = makeMockSession();
    const setSession = vi.fn();
    const setUndoStack = vi.fn();
    const showToast = vi.fn();
    const sentActions: string[] = [];

    vi.stubGlobal(
      'fetch',
      vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body || '{}')) as { action: string };
        sentActions.push(body.action);
        return jsonResp({
          affected: body.action === 'clear_noop_pruning' ? 0 : 2,
          recipe: {
            ...baseSession.recipe,
            prune_noops: body.action === 'adopt_noop_pruning' ? { '1': true } : {},
          },
          summary: baseSession.summary,
        });
      }),
    );

    const { result } = renderHook(() =>
      useCurationBatchActions({
        session: baseSession,
        setSession,
        setUndoStack,
        patchQueueRef: { current: Promise.resolve() },
        opSeqRef: { current: 0 },
        applyCurationPatch: vi.fn().mockResolvedValue(true),
        qc: new QueryClient(),
        showToast,
        tr: (zh) => zh,
      }),
    );

    await act(async () => {
      await result.current.handleToggleNoopPruning(true);
      await result.current.handleToggleNoopPruning(false);
      await result.current.handleUnifyTaskPhrasings();
    });

    expect(sentActions).toEqual(['adopt_noop_pruning', 'clear_noop_pruning', 'unify_task_phrasings']);
    expect(setSession).toHaveBeenCalledTimes(3);
    expect(showToast).toHaveBeenCalledWith(expect.stringContaining('物理重编码'));
    expect(showToast).toHaveBeenCalledWith('已关闭中段空操作帧剔除');
    expect(showToast).toHaveBeenCalledWith(expect.stringContaining('一键规范 2 条轨迹'));
  });
});
