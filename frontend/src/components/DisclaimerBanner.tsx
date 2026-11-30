import React from 'react';
import { ShieldAlert } from 'lucide-react';

interface DisclaimerBannerProps {
  compact?: boolean;
  text?: string;
}

export const DisclaimerBanner: React.FC<DisclaimerBannerProps> = ({ compact = false, text }) => {
  const defaultText =
    'RESEARCH & SCREENING-SUPPORT PROTOTYPE ONLY — Outputs indicate statistical movement/acoustic patterns relative to research cohorts. They do NOT establish a clinical diagnosis of Parkinson’s disease and cannot replace neurological examination.';

  return (
    <div
      className={`rounded-xl border border-amber-500/30 bg-amber-950/25 text-amber-200/90 flex items-start gap-3 ${
        compact ? 'px-3.5 py-2.5 text-xs' : 'px-4 py-3.5 text-xs sm:text-sm'
      }`}
    >
      <ShieldAlert className="w-4 h-4 sm:w-5 sm:h-5 text-amber-400 shrink-0 mt-0.5" />
      <p className="leading-relaxed">
        <span className="font-semibold text-amber-300">Non-Diagnostic Research Notice: </span>
        {text || defaultText}
      </p>
    </div>
  );
};
