import { useState } from 'react';
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithProviders } from '../../utils/render';
import MeasureField from '@/pages/assessment/MeasureField';

/** Controlled wrapper, as the assessment page uses it. */
const Harness = ({
  initial = 90,
  decimals = false,
  onValue,
}: {
  initial?: number | null;
  decimals?: boolean;
  onValue?: (v: number | null) => void;
}) => {
  const [value, setValue] = useState<number | null>(initial);
  return (
    <MeasureField
      factor="waist"
      label="Waist circumference"
      unit="cm"
      min={40}
      max={200}
      decimals={decimals}
      value={value}
      onChange={(v) => {
        setValue(v);
        onValue?.(v);
      }}
    />
  );
};

const input = () => screen.getByLabelText(/Waist circumference/) as HTMLInputElement;

describe('MeasureField', () => {
  it('labels the input and shows the accepted range', () => {
    renderWithProviders(<Harness />);
    expect(input()).toHaveValue('90');
    expect(screen.getByText('Value range: 40–200 cm')).toBeInTheDocument();
  });

  it('starts empty when the value is null', () => {
    renderWithProviders(<Harness initial={null} />);
    expect(input()).toHaveValue('');
  });

  it('blocks signs, exponents and (by default) decimals', async () => {
    renderWithProviders(<Harness initial={null} />);
    await userEvent.type(input(), '-1.5e');
    expect(input()).toHaveValue('15');
  });

  it('accepts one decimal place when allowed', async () => {
    const onValue = vi.fn();
    renderWithProviders(<Harness initial={null} decimals onValue={onValue} />);
    await userEvent.type(input(), '94.55');
    expect(input()).toHaveValue('94.5');
    expect(onValue).toHaveBeenLastCalledWith(94.5);
  });

  it('caps the number of digits to the maximum’s length', () => {
    renderWithProviders(<Harness initial={null} />);
    fireEvent.change(input(), { target: { value: '12345' } });
    expect(input()).toHaveValue('123');
  });

  it('never moves an out-of-range value: it shows an error instead', () => {
    const onValue = vi.fn();
    renderWithProviders(<Harness initial={null} onValue={onValue} />);
    fireEvent.change(input(), { target: { value: '5' } });
    fireEvent.blur(input());
    expect(input()).toHaveValue('5');
    expect(onValue).toHaveBeenLastCalledWith(5);
    expect(input()).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByText(/Enter a value between 40 and 200 cm/)).toBeInTheDocument();
  });

  it('reports an emptied field as null', () => {
    const onValue = vi.fn();
    renderWithProviders(<Harness onValue={onValue} />);
    fireEvent.change(input(), { target: { value: '' } });
    expect(input()).toHaveValue('');
    expect(onValue).toHaveBeenLastCalledWith(null);
  });
});
