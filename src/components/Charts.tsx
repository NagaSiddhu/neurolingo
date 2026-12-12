import React from 'react';

export interface PieSlice {
  label: string;
  value: number;
  color: string;
}

export function DecisionPieChart({ slices }: { slices: PieSlice[] }) {
  const total = slices.reduce((sum, s) => sum + s.value, 0);
  if (total === 0) {
    return (
      <div className="flex h-56 items-center justify-center text-sm text-slate-500">
        No messages processed yet. Run a simulation to populate decision metrics.
      </div>
    );
  }

  const cx = 100;
  const cy = 100;
  const r = 76;
  const innerR = 46;
  let currentAngle = -Math.PI / 2;

  const paths = slices
    .filter((s) => s.value > 0)
    .map((slice) => {
      const frac = slice.value / total;
      if (frac >= 0.9999) {
        return {
          ...slice,
          isFull: true,
          d: '',
        };
      }
      const angle = frac * 2 * Math.PI;
      const x1 = cx + r * Math.cos(currentAngle);
      const y1 = cy + r * Math.sin(currentAngle);
      const x2 = cx + r * Math.cos(currentAngle + angle);
      const y2 = cy + r * Math.sin(currentAngle + angle);
      const ix1 = cx + innerR * Math.cos(currentAngle + angle);
      const iy1 = cy + innerR * Math.sin(currentAngle + angle);
      const ix2 = cx + innerR * Math.cos(currentAngle);
      const iy2 = cy + innerR * Math.sin(currentAngle);
      const largeArc = angle > Math.PI ? 1 : 0;
      const d = `M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2} L ${ix1} ${iy1} A ${innerR} ${innerR} 0 ${largeArc} 0 ${ix2} ${iy2} Z`;
      currentAngle += angle;
      return { ...slice, isFull: false, d };
    });

  return (
    <div className="flex flex-col xl:flex-row items-center gap-5">
      <svg viewBox="0 0 200 200" className="h-44 w-44 shrink-0" role="img" aria-label="Firewall decision breakdown">
        {paths.map((p) =>
          p.isFull ? (
            <g key={p.label}>
              <circle cx={cx} cy={cy} r={r} fill={p.color} />
              <circle cx={cx} cy={cy} r={innerR} fill="#ffffff" />
            </g>
          ) : (
            <path key={p.label} d={p.d} fill={p.color} stroke="#ffffff" strokeWidth="1.5" />
          ),
        )}
        <text x={cx} y={cy - 4} textAnchor="middle" className="fill-slate-900 text-xl font-semibold font-mono">
          {total}
        </text>
        <text x={cx} y={cy + 14} textAnchor="middle" className="fill-slate-500 text-[11px]">
          messages
        </text>
      </svg>

      <div className="flex-1 w-full min-w-0 space-y-2.5">
        {slices.map((s) => {
          const pct = total > 0 ? ((s.value / total) * 100).toFixed(1) : '0.0';
          return (
            <div
              key={s.label}
              className="flex items-center justify-between gap-4 text-xs border-b border-slate-100 pb-1.5 last:border-0"
            >
              <div className="flex items-center gap-2 min-w-0">
                <span className="h-2.5 w-2.5 rounded-sm shrink-0" style={{ backgroundColor: s.color }} />
                <span className="font-medium text-slate-700 whitespace-nowrap">{s.label}</span>
              </div>
              <div className="font-mono tabular-nums text-slate-900 whitespace-nowrap shrink-0">
                {s.value} <span className="text-slate-400">({pct}%)</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function HorizontalBarChart({
  items,
  unit = '%',
  maxVal = 100,
}: {
  items: { label: string; value: number; subtext?: string; color?: string }[];
  unit?: string;
  maxVal?: number;
}) {
  return (
    <div className="space-y-3">
      {items.map((item) => {
        const pct = Math.min(100, Math.max(0, (item.value / maxVal) * 100));
        return (
          <div key={item.label} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700 truncate pr-3">{item.label}</span>
              <span className="font-mono tabular-nums text-slate-900 shrink-0">
                {item.value.toFixed(1)}
                {unit}
                {item.subtext ? <span className="text-slate-400 ml-1.5">{item.subtext}</span> : null}
              </span>
            </div>
            <div className="h-2 w-full rounded-sm bg-slate-100 overflow-hidden">
              <div
                className="h-full rounded-sm transition-all duration-200"
                style={{ width: `${pct}%`, backgroundColor: item.color ?? '#0F766E' }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function LinePlot({
  series,
  xLabel,
  yLabel,
  diagonalReference = false,
  xIsPercent = false,
}: {
  series: {
    name: string;
    color: string;
    points: { x: number; y: number }[];
  }[];
  xLabel: string;
  yLabel: string;
  diagonalReference?: boolean;
  xIsPercent?: boolean;
}) {
  const w = 460;
  const h = 236;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const allX = series.flatMap((s) => s.points.map((p) => p.x));
  const maxX = Math.max(1, ...allX);
  const minX = Math.min(0, ...allX);

  const toX = (x: number) => padL + ((x - minX) / (maxX - minX || 1)) * plotW;
  const toY = (y: number) => padT + (1 - Math.min(1, Math.max(0, y))) * plotH;

  const xTicks = [minX, (minX + maxX) / 2, maxX];

  return (
    <div className="space-y-2">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-56" role="img" aria-label={`${yLabel} vs ${xLabel}`}>
        {/* Grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#E2E8F0" strokeWidth="1" />
              <text x={padL - 8} y={y + 3} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {/* Diagonal y=x reference for ROC */}
        {diagonalReference && (
          <line
            x1={toX(minX)}
            y1={toY(0)}
            x2={toX(maxX)}
            y2={toY(1)}
            stroke="#94A3B8"
            strokeWidth="1"
            strokeDasharray="4 4"
          />
        )}

        {/* Series paths */}
        {series.map((s) => {
          const d = s.points
            .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.x).toFixed(1)} ${toY(p.y).toFixed(1)}`)
            .join(' ');
          return (
            <g key={s.name}>
              <path d={d} fill="none" stroke={s.color} strokeWidth="2.2" />
              {s.points.length <= 30 &&
                s.points.map((p, idx) => (
                  <circle key={idx} cx={toX(p.x)} cy={toY(p.y)} r="2.5" fill={s.color} />
                ))}
            </g>
          );
        })}

        {/* Axes */}
        <line x1={padL} y1={padT} x2={padL} y2={h - padB} stroke="#CBD5E1" strokeWidth="1" />
        <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} stroke="#CBD5E1" strokeWidth="1" />

        {/* X ticks */}
        {xTicks.map((t, i) => (
          <text
            key={i}
            x={toX(t)}
            y={h - padB + 14}
            textAnchor={i === 0 ? 'start' : i === xTicks.length - 1 ? 'end' : 'middle'}
            className="fill-slate-400 text-[10px] font-mono"
          >
            {xIsPercent ? `${(t * 100).toFixed(0)}%` : Number.isInteger(t) ? t : t.toFixed(1)}
          </text>
        ))}

        <text x={padL + plotW / 2} y={h - 6} textAnchor="middle" className="fill-slate-500 text-[11px]">
          {xLabel}
        </text>
      </svg>

      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
        {series.map((s) => (
          <div key={s.name} className="flex items-center gap-1.5">
            <span className="h-0.5 w-4 inline-block" style={{ backgroundColor: s.color }} />
            <span>{s.name}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ReliabilityDiagram({
  bins,
}: {
  bins: {
    binIndex: number;
    binStart: number;
    binEnd: number;
    meanConfidence: number;
    accuracy: number;
    count: number;
  }[];
}) {
  const w = 460;
  const h = 242;
  const padL = 44;
  const padR = 16;
  const padT = 24;
  const padB = 42;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const barW = plotW / bins.length;

  const toX = (v: number) => padL + v * plotW;
  const toY = (v: number) => padT + (1 - Math.min(1, Math.max(0, v))) * plotH;

  return (
    <div className="space-y-2">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-56" role="img" aria-label="Calibration reliability diagram">
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = toY(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#E2E8F0" strokeWidth="1" />
              <text x={padL - 8} y={y + 3} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        {bins.map((b) => {
          const x = padL + b.binIndex * barW + 3;
          const bw = Math.max(4, barW - 6);
          if (b.count === 0) {
            return (
              <rect
                key={b.binIndex}
                x={x}
                y={toY(0.02)}
                width={bw}
                height={toY(0) - toY(0.02)}
                fill="#F1F5F9"
                rx="2"
              />
            );
          }
          const yTop = toY(b.accuracy);
          const barH = toY(0) - yTop;
          return (
            <g key={b.binIndex}>
              <rect x={x} y={yTop} width={bw} height={barH} fill="#0F766E" opacity="0.85" rx="2" />
              <text
                x={x + bw / 2}
                y={yTop - 6}
                textAnchor="middle"
                className="fill-slate-700 text-[9px] font-mono"
              >
                n={b.count}
              </text>
            </g>
          );
        })}

        {/* Ideal diagonal y=x */}
        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(1)}
          y2={toY(1)}
          stroke="#475569"
          strokeWidth="1.2"
          strokeDasharray="4 4"
        />

        <line x1={padL} y1={padT} x2={padL} y2={h - padB} stroke="#CBD5E1" strokeWidth="1" />
        <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} stroke="#CBD5E1" strokeWidth="1" />

        {[0, 0.5, 1].map((t, idx) => (
          <text
            key={t}
            x={toX(t)}
            y={h - padB + 14}
            textAnchor={idx === 0 ? 'start' : idx === 2 ? 'end' : 'middle'}
            className="fill-slate-400 text-[10px] font-mono"
          >
            {(t * 100).toFixed(0)}%
          </text>
        ))}

        <text x={padL + plotW / 2} y={h - 6} textAnchor="middle" className="fill-slate-500 text-[11px]">
          Predicted Confidence Bin
        </text>
      </svg>

      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
        <div className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 inline-block bg-teal-700 rounded-sm" />
          <span>Empirical Accuracy per Bin</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="h-0.5 w-4 inline-block border-t border-dashed border-slate-600" />
          <span>Perfect Calibration</span>
        </div>
      </div>
    </div>
  );
}
