/**
 * MeasureField — number input for one value on the assessment form.
 * Bold label above, marker icon + unit inside, and the accepted range below.
 *
 * The field may stay blank (null). A value outside [min, max] is shown as an
 * error and is never moved to the nearest limit: a real result must reach the
 * model unchanged, or be corrected by the patient.
 */
import { useEffect, useState } from 'react';
import { InputAdornment, TextField } from '@mui/material';
import { FACTORS } from '../../theme/factors';
import { factorVar } from '../../theme/cssVars';
import type { FactorKey } from '../../theme/tokens';
import './MeasureField.css';

export interface MeasureFieldProps {
  factor?: FactorKey;
  label: string;
  unit: string;
  value: number | null;
  min: number;
  max: number;
  onChange: (v: number | null) => void;
  /** Allow one decimal place (lab results, waist). Default: whole numbers. */
  decimals?: boolean;
  optional?: boolean;
}

/** Keys that would let a sign or exponent into a number field */
const BLOCKED_KEYS = new Set(['e', 'E', '+', '-']);

const isOutOfRange = (value: number | null, min: number, max: number) =>
  value !== null && (value < min || value > max);

const MeasureField = ({ factor, label, unit, value, min, max, onChange, decimals = false, optional = false }: MeasureFieldProps) => {
  const Icon = factor ? FACTORS[factor].icon : null;
  const id = `as-field-${label.toLowerCase().replace(/[^a-z]+/g, '-')}`;

  // Keep the typed text locally so "44." can be typed on the way to "44.5".
  const [text, setText] = useState(value === null ? '' : String(value));
  useEffect(() => {
    const parsed = text === '' ? null : Number(text);
    if (parsed !== value) setText(value === null ? '' : String(value));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  const handleChange = (raw: string) => {
    const cleaned = decimals ? raw.replace(/[^\d.]/g, '').replace(/^(\d*\.\d?).*$/, '$1') : raw.replace(/\D/g, '');
    const capped = cleaned.slice(0, String(max).length + (decimals ? 2 : 0));
    setText(capped);
    const n = capped === '' || capped === '.' ? null : Number(capped);
    onChange(n !== null && Number.isFinite(n) ? n : null);
  };

  const error = isOutOfRange(value, min, max);
  const helper = error
    ? `Enter a value between ${min} and ${max} ${unit}. Please check the result.`
    : `Value range: ${min}–${max} ${unit}${optional ? ' · leave blank if not tested' : ''}`;

  return (
    <div className="as-measure" style={factor ? { ['--f' as string]: factorVar(factor) } : undefined}>
      <label htmlFor={id} className="as-label as-measure__label">
        {label}
        {optional && <span className="as-measure__optional"> (optional)</span>}
      </label>
      <TextField
        fullWidth
        id={id}
        type="text"
        value={text}
        error={error}
        onKeyDown={(e) => {
          if (BLOCKED_KEYS.has(e.key)) e.preventDefault();
        }}
        onChange={(e) => handleChange(e.target.value)}
        helperText={helper}
        slotProps={{
          htmlInput: {
            inputMode: decimals ? 'decimal' : 'numeric',
            'aria-invalid': error || undefined,
          },
          input: {
            startAdornment: Icon ? (
              <InputAdornment position="start">
                <span className="as-measure__icon" aria-hidden>
                  <Icon />
                </span>
              </InputAdornment>
            ) : undefined,
            endAdornment: <InputAdornment position="end">{unit}</InputAdornment>,
          },
        }}
      />
    </div>
  );
};

export default MeasureField;
