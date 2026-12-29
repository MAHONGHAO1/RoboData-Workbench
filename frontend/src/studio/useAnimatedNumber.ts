import { useEffect, useRef, useState } from 'react';

export function useAnimatedNumber(target: number, durationMs = 380): number {
  const rounded = Math.round(target);
  const [display, setDisplay] = useState(rounded);
  const prevRef = useRef(rounded);

  useEffect(() => {
    const from = prevRef.current;
    const to = rounded;
    prevRef.current = to;
    if (from === to) {
      setDisplay(to);
      return;
    }
    const reduced =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced || typeof window === 'undefined' || typeof window.requestAnimationFrame !== 'function') {
      setDisplay(to);
      return;
    }
    const start = performance.now();
    let rafId = 0;
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(Math.round(from + (to - from) * eased));
      if (progress < 1) {
        rafId = window.requestAnimationFrame(tick);
      }
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [rounded, durationMs]);

  return display;
}
