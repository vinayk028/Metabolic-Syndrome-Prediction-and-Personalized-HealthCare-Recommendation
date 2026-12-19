/**
 * Marker helpers for the assessment page and dashboard — status + reference range for each
 * of the five markers, derived from the shared thresholds in theme/factors.ts.
 * Display only; the prediction itself comes from the backend.
 */
import { getFactorStatus, GLUCOSE_CUT, HDL_CUT, STATUS_TO_RISK, WAIST_CUT, type FactorStatus } from './factors';
import type { CriterionKey, CriterionState } from '../types/types';
import type { FactorKey, RiskKey } from './tokens';
import type { RangeZone } from '../components/ui/RangeBar';

export const STATUS_LABEL: Record<FactorStatus, string> = {
  normal: 'In range',
  borderline: 'Borderline',
  elevated: 'Out of range',
};

export interface MarkerRow {
  key: FactorKey;
  value: number;
  display: string;
  unit: string;
  status: FactorStatus;
  risk: RiskKey;
  min: number;
  max: number;
  zones: RangeZone[];
}

const isNum = (n: number) => Number.isFinite(n);

/** Reference range zones per marker (ascending). HDL is "lower is worse". */
const rangeFor = (key: FactorKey, gender: string): { min: number; max: number; zones: RangeZone[] } => {
  const woman = gender === 'Women';
  switch (key) {
    case 'waist': {
      const cut = woman ? WAIST_CUT.Women : WAIST_CUT.Men;
      return {
        min: 60,
        max: 140,
        zones: [
          { to: cut - 5, risk: 'low' },
          { to: cut, risk: 'medium' },
          { to: 140, risk: 'high' },
        ],
      };
    }
    case 'bloodPressure':
      return {
        min: 90,
        max: 180,
        zones: [
          { to: 120, risk: 'low' },
          { to: 130, risk: 'medium' },
          { to: 180, risk: 'high' },
        ],
      };
    case 'glucose':
      return {
        min: 60,
        max: 160,
        zones: [
          { to: 100, risk: 'low' },
          { to: GLUCOSE_CUT, risk: 'medium' },
          { to: 160, risk: 'high' },
        ],
      };
    case 'triglycerides':
      return {
        min: 50,
        max: 300,
        zones: [
          { to: 120, risk: 'low' },
          { to: 150, risk: 'medium' },
          { to: 300, risk: 'high' },
        ],
      };
    case 'hdl': {
      const cut = HDL_CUT;
      return {
        min: 20,
        max: 90,
        zones: [
          { to: cut, risk: 'high' },
          { to: cut + 10, risk: 'medium' },
          { to: 90, risk: 'low' },
        ],
      };
    }
  }
};

/** Status for a single marker, or null while the input is empty/invalid. */
const markerStatus = (key: FactorKey, value: number, gender: string, secondary?: number): FactorStatus | null => {
  if (!isNum(value) || (secondary !== undefined && !isNum(secondary))) return null;
  return getFactorStatus(key, value, gender, secondary);
};

type Num = number | null | undefined;

interface Inputs {
  gender: string;
  systolicBP: Num;
  diastolicBP: Num;
  waistCircumference: Num;
  hdlCholesterol?: Num;
  triglyceride?: Num;
  fpg?: Num;
  /** The model's verdict per criterion. "met" wins (e.g. a past diagnosis counts). */
  criteria?: Partial<Record<CriterionKey, CriterionState>>;
}

const CRITERION_FOR: Record<FactorKey, CriterionKey> = {
  waist: 'high waist',
  bloodPressure: 'high blood pressure',
  glucose: 'high glucose',
  triglycerides: 'high triglycerides',
  hdl: 'low HDL',
};

/** Keep the display in line with the model: met → out of range; not met → at most borderline. */
const applyCriterion = (status: FactorStatus, state?: CriterionState): FactorStatus => {
  if (state === 'met') return 'elevated';
  if (state === 'not met' && status === 'elevated') return 'borderline';
  return status;
};

/** Rows for every marker we have a value for, in the canonical order. */
export const buildMarkerRows = (i: Inputs): MarkerRow[] => {
  const raw: { key: FactorKey; value?: Num; display?: string; unit: string; secondary?: Num }[] = [
    { key: 'waist', value: i.waistCircumference, unit: 'cm' },
    {
      key: 'bloodPressure',
      value: i.systolicBP,
      secondary: i.diastolicBP,
      display: `${i.systolicBP}/${i.diastolicBP}`,
      unit: 'mmHg',
    },
    { key: 'glucose', value: i.fpg, unit: 'mg/dL' },
    { key: 'triglycerides', value: i.triglyceride, unit: 'mg/dL' },
    { key: 'hdl', value: i.hdlCholesterol, unit: 'mg/dL' },
  ];

  return raw.flatMap((r) => {
    if (r.value === undefined || r.value === null) return [];
    const secondary = r.secondary === null ? NaN : r.secondary;
    const base = markerStatus(r.key, r.value, i.gender, secondary);
    if (!base) return [];
    const status = applyCriterion(base, i.criteria?.[CRITERION_FOR[r.key]]);
    return [
      {
        key: r.key,
        value: r.value,
        display: r.display ?? String(r.value),
        unit: r.unit,
        status,
        risk: STATUS_TO_RISK[status],
        ...rangeFor(r.key, i.gender),
      },
    ];
  });
};
