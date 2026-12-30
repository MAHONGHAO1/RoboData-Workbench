import { Check, ChevronDown, ChevronRight, Copy, HardDrive, Loader2, Scissors, Zap } from 'lucide-react';
import { Button } from '../../components/ui/button';
import { Input } from '../../components/ui/input';
import { cn } from '../../lib/utils';
import { useI18n } from '../i18n';
import { translateBackendText } from '../i18n_messages';
import type { AccelModeOption, ExportFormatOption, TransformSpec } from '../types';
import { TransformToolboxPanel } from './TransformToolboxPanel';

interface StepExportAdvancedOptionsProps {
  advancedOpen: boolean;
  onToggleOpen: () => void;
  requiresPhysical: boolean;
  mode: 'logical' | 'physical';
  onModeChange: (mode: 'logical' | 'physical') => void;
  exportFormat: ExportFormatOption;
  onExportFormatChange: (fmt: ExportFormatOption) => void;
  transforms: TransformSpec;
  onTransformsChange: (next: TransformSpec) => void;
  sourceFps: number;
  accelMode: AccelModeOption;
  onAccelModeChange: (mode: AccelModeOption) => void;
  onOpenSettingsClick?: () => void;
  minFrames: string;
  onMinFramesChange: (val: string) => void;
  skipShort: boolean;
  onSkipShortChange: (checked: boolean) => void;
  valRatio: string;
  onValRatioChange: (val: string) => void;
  hasSegments: boolean;
  subtaskMode: 'split_episodes' | 'dense_task_index';
  onSubtaskModeChange: (mode: 'split_episodes' | 'dense_task_index') => void;
  lerobotEditCommand: string;
  copiedCli: boolean;
  onCopyCli: () => void;
  pruneNoopsEnabled?: boolean;
  midNoopEpisodesCount?: number;
  midNoopFramesCount?: number;
  busyNoopAction?: boolean;
  onTogglePruneNoops?: (enable: boolean) => Promise<void> | void;
}

export function StepExportAdvancedOptions({
  advancedOpen,
  onToggleOpen,
  requiresPhysical,
  mode,
  onModeChange,
  exportFormat,
  onExportFormatChange,
  transforms,
  onTransformsChange,
  sourceFps,
  accelMode,
  onAccelModeChange,
  onOpenSettingsClick,
  minFrames,
  onMinFramesChange,
  skipShort,
  onSkipShortChange,
  valRatio,
  onValRatioChange,
  hasSegments,
  subtaskMode,
  onSubtaskModeChange,
  lerobotEditCommand,
  copiedCli,
  onCopyCli,
  pruneNoopsEnabled = false,
  midNoopEpisodesCount = 0,
  midNoopFramesCount = 0,
  busyNoopAction = false,
  onTogglePruneNoops,
}: StepExportAdvancedOptionsProps) {
  const { lang, t } = useI18n();

  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60">
      <button
        type="button"
        onClick={onToggleOpen}
        className="flex w-full items-center justify-between px-3.5 py-2 text-xs font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] cursor-pointer"
      >
        <span>{t('更多高级设置', 'Advanced Options')}</span>
        {advancedOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
      </button>

      {advancedOpen && (
        <div className="border-t border-[var(--border-subtle)] p-3.5 space-y-3 text-xs">
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              disabled={requiresPhysical}
              onClick={() => !requiresPhysical && onModeChange('logical')}
              className={cn(
                'flex items-center gap-1.5 rounded-lg border px-3 py-2 text-left font-medium',
                requiresPhysical ? 'opacity-45 cursor-not-allowed' : 'cursor-pointer',
                !requiresPhysical && mode === 'logical'
                  ? 'border-sky-500 bg-sky-50/70 text-sky-800 dark:bg-sky-500/15 dark:text-sky-200'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-panel)]',
              )}
            >
              <Zap className="h-3.5 w-3.5 shrink-0" />
              <span>{t('极速硬链接', 'Zero-Copy Hardlink')}</span>
            </button>

            <button
              type="button"
              onClick={() => onModeChange('physical')}
              className={cn(
                'flex items-center gap-1.5 rounded-lg border px-3 py-2 text-left font-medium cursor-pointer',
                requiresPhysical || mode === 'physical'
                  ? 'border-sky-500 bg-sky-50/70 text-sky-800 dark:bg-sky-500/15 dark:text-sky-200'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-panel)]',
              )}
            >
              <HardDrive className="h-3.5 w-3.5 shrink-0" />
              <span>{t('物理重切打包', 'Physical Re-Cut H.264')}</span>
            </button>
          </div>

          <TransformToolboxPanel
            exportFormat={exportFormat}
            onExportFormatChange={onExportFormatChange}
            transforms={transforms}
            onTransformsChange={onTransformsChange}
            sourceFps={sourceFps}
          />

          {onTogglePruneNoops && (
            <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2.5 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex flex-wrap items-center gap-1.5">
                  <Scissors className="h-3.5 w-3.5 text-sky-500 dark:text-sky-400 shrink-0" />
                  <span className="font-medium text-[11px] text-[var(--fg-primary)]">
                    {t('中段空操作帧剔除（可选）', 'Mid-Episode No-Op Pruning (Opt-in)')}
                  </span>
                  {pruneNoopsEnabled ? (
                    <span className="rounded-full bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                      {t('已启用', 'Enabled')}
                    </span>
                  ) : midNoopEpisodesCount > 0 ? (
                    <span className="rounded-full bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-[var(--warn)]">
                      {t(`${midNoopEpisodesCount} 条 / ${midNoopFramesCount} 帧`, `${midNoopEpisodesCount} eps / ${midNoopFramesCount}f`)}
                    </span>
                  ) : (
                    <span className="rounded-full bg-[var(--bg-canvas)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                      {t('未检出停顿帧', 'None detected')}
                    </span>
                  )}
                </div>
                <Button
                  type="button"
                  variant={pruneNoopsEnabled ? 'secondary' : 'outline'}
                  size="xs"
                  disabled={busyNoopAction || (!pruneNoopsEnabled && midNoopEpisodesCount === 0)}
                  onClick={() => void onTogglePruneNoops(!pruneNoopsEnabled)}
                >
                  {busyNoopAction && <Loader2 className="h-3 w-3 animate-spin" />}
                  <span>
                    {pruneNoopsEnabled
                      ? t('关闭空操作剔除', 'Clear No-Op Pruning')
                      : t('启用中段空操作剔除', 'Enable No-Op Pruning')}
                  </span>
                </Button>
              </div>
              <p className="text-[11px] leading-relaxed text-[var(--fg-muted)]">
                {t(
                  '默认不包含在一键自动清洗中；启用后将自动切换为物理重编码导出，剔除轨迹中段静止空操作帧并重建单调时间戳。',
                  'Excluded from default 1-click Auto-Clean. Enabling switches export to physical re-encoding to strip mid-episode no-op pauses and rebuild monotonic timestamps.',
                )}
              </p>
            </div>
          )}

          {(requiresPhysical || mode === 'physical') && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px] text-[var(--fg-muted)]">
                <span>{t('加速引擎（本次覆盖）', 'Acceleration Engine (Override)')}</span>
                {onOpenSettingsClick && (
                  <button
                    type="button"
                    onClick={onOpenSettingsClick}
                    className="text-sky-500 dark:text-sky-400 hover:underline cursor-pointer"
                  >
                    {t('查看硬件自检 / 全局设置', 'Hardware check & global settings')}
                  </button>
                )}
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                {([
                  { id: 'auto', zh: '自动自适应', en: 'Auto' },
                  { id: 'gpu', zh: '优先 GPU', en: 'Prefer GPU' },
                  { id: 'cpu_mp', zh: 'CPU 多进程', en: 'CPU Multi-Proc' },
                  { id: 'cpu_compat', zh: 'CPU 兼容', en: 'CPU Compat' },
                ] as const).map((opt) => {
                  const active = accelMode === opt.id || (opt.id === 'cpu_compat' && accelMode === 'compat');
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onAccelModeChange(opt.id)}
                      className={cn(
                        'rounded-lg border px-2 py-1.5 text-center font-medium cursor-pointer text-[11px]',
                        active
                          ? 'border-sky-500 bg-sky-50/70 text-sky-800 dark:bg-sky-500/15 dark:text-sky-200'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-panel)]',
                      )}
                    >
                      {lang === 'en' ? opt.en : opt.zh}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
            <div className="space-y-1">
              <label className="text-[11px] text-[var(--fg-muted)]">{t('最短帧数', 'Min Frames')}</label>
              <Input
                type="number"
                min={1}
                max={10000}
                value={minFrames}
                onChange={(e) => onMinFramesChange(e.target.value)}
                className="h-8 text-xs"
              />
              <label className="inline-flex items-center gap-1 text-[11px] text-[var(--fg-muted)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={skipShort}
                  onChange={(e) => onSkipShortChange(e.target.checked)}
                />
                <span>{t('跳过过短', 'Skip short')}</span>
              </label>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-[var(--fg-muted)]">{t('验证集比例', 'Val Split Ratio')}</label>
              <Input
                type="number"
                min={0}
                max={0.49}
                step={0.05}
                value={valRatio}
                onChange={(e) => onValRatioChange(e.target.value)}
                className="h-8 text-xs"
              />
            </div>

            {hasSegments && (
              <div className="space-y-1">
                <label className="text-[11px] text-[var(--fg-muted)]">{t('子任务模式', 'Subtask Mode')}</label>
                <div className="flex gap-1">
                  <Button
                    variant={subtaskMode === 'split_episodes' ? 'default' : 'secondary'}
                    size="xs"
                    onClick={() => onSubtaskModeChange('split_episodes')}
                  >
                    {t('拆分', 'Split')}
                  </Button>
                  <Button
                    variant={subtaskMode === 'dense_task_index' ? 'default' : 'secondary'}
                    size="xs"
                    onClick={() => onSubtaskModeChange('dense_task_index')}
                  >
                    {t('稠密', 'Dense')}
                  </Button>
                </div>
              </div>
            )}
          </div>

          <div className="space-y-1 border-t border-[var(--border-subtle)] pt-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] text-[var(--fg-muted)]">LeRobot CLI</span>
              <Button variant="ghost" size="xs" onClick={onCopyCli}>
                {copiedCli ? <Check className="h-3 w-3 text-[var(--ok)]" /> : <Copy className="h-3 w-3" />}
                <span>{copiedCli ? t('已复制', 'Copied') : t('复制', 'Copy')}</span>
              </Button>
            </div>
            <pre className="overflow-x-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-2 font-mono text-[11px] text-[var(--fg-secondary)]">
              {translateBackendText(lerobotEditCommand, lang)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
