import { useEffect, useState } from 'react';
import { AlertTriangle, Loader2, Sparkles, Tags } from 'lucide-react';
import { Button } from '../../components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '../../components/ui/dialog';
import { Input } from '../../components/ui/input';
import { useI18n } from '../i18n';
import type { LanguageQcSummary } from '../types';

interface RelabelModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  keptCount: number;
  languageQc?: LanguageQcSummary | null;
  onApply: (payload: {
    task_text?: string;
    find_text?: string;
    replace_text?: string;
  }) => Promise<void>;
  onUnifyPhrasings?: () => Promise<void>;
}

export function RelabelModal({
  open,
  onOpenChange,
  keptCount,
  languageQc,
  onApply,
  onUnifyPhrasings,
}: RelabelModalProps) {
  const { t } = useI18n();
  const [mode, setMode] = useState<'set' | 'replace'>('set');
  const [taskText, setTaskText] = useState('');
  const [findText, setFindText] = useState('');
  const [replaceText, setReplaceText] = useState('');
  const [busy, setBusy] = useState(false);
  const [unifying, setUnifying] = useState(false);
  const [error, setError] = useState('');

  const phrasingClusters = languageQc?.phrasing_clusters ?? [];
  const affectedUnifyCount =
    Object.keys(languageQc?.suggested_overrides ?? {}).length ||
    phrasingClusters.reduce((acc, c) => acc + c.affected_episodes.length, 0);
  const missingPlaceholderCount = languageQc?.missing_or_placeholder_episodes?.length ?? 0;

  useEffect(() => {
    if (open) {
      setError('');
      setTaskText('');
      setFindText('');
      setReplaceText('');
    }
  }, [open]);

  const handleUnify = async () => {
    if (!onUnifyPhrasings || unifying || busy) return;
    setError('');
    setUnifying(true);
    try {
      await onUnifyPhrasings();
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : t('一键统一措辞失败', 'Failed to unify task phrasings'));
    } finally {
      setUnifying(false);
    }
  };

  const handleSubmit = async () => {
    setError('');
    if (mode === 'set' && !taskText.trim()) {
      setError(t('请输入新的统一任务指令', 'Please enter a new unified task instruction'));
      return;
    }
    if (mode === 'replace' && !findText) {
      setError(t('请输入要查找替换的文本', 'Please enter the text to find and replace'));
      return;
    }
    setBusy(true);
    try {
      await onApply(
        mode === 'set'
          ? { task_text: taskText.trim() }
          : { find_text: findText, replace_text: replaceText },
      );
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : t('批量改指令失败', 'Batch relabel failed'));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Tags className="h-4 w-4 text-sky-400" />
            <span>{t(`批量修改任务语言指令（${keptCount} 条未剔除轨迹）`, `Batch Relabel Task Instructions (${keptCount} kept episodes)`)}</span>
          </DialogTitle>
          <DialogDescription>
            {t(
              '无损记录在 recipe.json，导出 LeRobot v3.0 时自动重建 meta/tasks.parquet 与 task_index，原目录 100% 只读。',
              'Non-destructively saved in recipe.json. Exporting to LeRobot v3.0 automatically rebuilds meta/tasks.parquet and task_index while keeping the source directory 100% read-only.',
            )}
          </DialogDescription>
        </DialogHeader>

        {phrasingClusters.length > 0 && (
          <div
            role="status"
            className="mb-3 rounded-lg border border-amber-500/35 bg-[var(--warn-soft)] p-3 space-y-2 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-semibold text-[var(--warn)]">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>
                  {t(
                    `发现 ${phrasingClusters.length} 组同义任务措辞不统一（可规范 ${affectedUnifyCount} 条轨迹）`,
                    `Detected ${phrasingClusters.length} inconsistent phrasing group(s) (${affectedUnifyCount} episode(s) to normalize)`,
                  )}
                </span>
              </div>
              {onUnifyPhrasings && (
                <Button
                  type="button"
                  variant="warning"
                  size="xs"
                  disabled={unifying || busy}
                  onClick={() => void handleUnify()}
                >
                  {unifying ? <Loader2 className="h-3 w-3 animate-spin" /> : <Sparkles className="h-3 w-3" />}
                  <span>{t('一键统一措辞', '1-Click Unify Phrasings')}</span>
                </Button>
              )}
            </div>
            <div className="space-y-1 text-[11px] text-[var(--fg-secondary)]">
              {phrasingClusters.slice(0, 3).map((cluster) => (
                <div key={cluster.normalized_key} className="flex flex-wrap items-center gap-1.5">
                  <span className="truncate">
                    {cluster.variants.map((v) => `"${v.task}" (${v.count})`).join(' / ')}
                  </span>
                  <span className="font-mono text-[var(--fg-muted)]">→</span>
                  <span className="rounded bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--fg-primary)]">
                    {cluster.canonical_task}
                  </span>
                </div>
              ))}
              {phrasingClusters.length > 3 && (
                <div className="text-[10px] text-[var(--fg-muted)]">
                  {t(`另有 ${phrasingClusters.length - 3} 组同义措辞`, `+${phrasingClusters.length - 3} more cluster(s)`)}
                </div>
              )}
            </div>
          </div>
        )}

        {missingPlaceholderCount > 0 && (
          <div className="mb-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-1.5 text-[11px] text-[var(--fg-secondary)]">
            {t(
              `语言体检提示：另有 ${missingPlaceholderCount} 条轨迹的任务指令缺失或为通用占位符，可直接使用下方批量重写。`,
              `Language QC: ${missingPlaceholderCount} episode(s) have missing or placeholder task instructions — relabel below.`,
            )}
          </div>
        )}

        <div className="mb-3 grid grid-cols-2 gap-2">
          <Button type="button" variant={mode === 'set' ? 'default' : 'secondary'} size="sm" onClick={() => { setMode('set'); setError(''); }}>
            {t('统一设为新指令', 'Set Unified Instruction')}
          </Button>
          <Button type="button" variant={mode === 'replace' ? 'default' : 'secondary'} size="sm" onClick={() => { setMode('replace'); setError(''); }}>
            {t('查找并替换错别字', 'Find & Replace Text')}
          </Button>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!busy && keptCount > 0) void handleSubmit();
          }}
        >
          {mode === 'set' ? (
            <div className="mb-4 space-y-1.5">
              <label className="text-xs text-[var(--fg-secondary)]">
                {t('新的任务指令（应用到所有未剔除轨迹）', 'New Task Instruction (applied to all kept episodes)')}
              </label>
              <Input
                value={taskText}
                onChange={(e) => setTaskText(e.target.value)}
                placeholder={t('例如：pick up the red mug and place it on the tray', 'e.g. pick up the red mug and place it on the tray')}
              />
            </div>
          ) : (
            <div className="mb-4 space-y-2.5">
              <div className="space-y-1">
                <label className="text-xs text-[var(--fg-secondary)]">{t('查找旧词', 'Find Text')}</label>
                <Input
                  value={findText}
                  onChange={(e) => setFindText(e.target.value)}
                  placeholder={t('例如：Robot Demonstration', 'e.g. Robot Demonstration')}
                />
              </div>
              <div className="space-y-1">
                <label className="text-xs text-[var(--fg-secondary)]">{t('替换为', 'Replace With')}</label>
                <Input
                  value={replaceText}
                  onChange={(e) => setReplaceText(e.target.value)}
                  placeholder={t('例如：pick cube into bin', 'e.g. pick cube into bin')}
                />
              </div>
            </div>
          )}

          {error && (
            <div className="mb-3 rounded-md border border-[var(--danger)]/35 bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
              {error}
            </div>
          )}

          <div className="flex justify-end gap-2">
            <Button type="button" variant="ghost" size="sm" onClick={() => onOpenChange(false)}>
              {t('取消', 'Cancel')}
            </Button>
            <Button type="submit" variant="default" size="sm" disabled={busy || unifying || keptCount === 0}>
              {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>{t('应用批量改指令', 'Apply Batch Relabel')}</span>
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
