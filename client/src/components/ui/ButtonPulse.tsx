/**
 * ButtonPulse — the heartbeat loader, sized to sit inside a button while it works.
 * Draws in the button's text colour; the label is read by screen readers only.
 */
import { Box } from '@mui/material';
import PulseLine from './PulseLine';

/** Hidden on screen, still read by screen readers. */
const visuallyHidden = {
  position: 'absolute',
  width: 1,
  height: 1,
  overflow: 'hidden',
  clip: 'rect(0 0 0 0)',
  whiteSpace: 'nowrap',
} as const;

interface ButtonPulseProps {
  /** What is happening, for screen readers, e.g. "Signing in…" */
  label?: string;
  width?: number;
}

const ButtonPulse = ({ label = 'Working…', width = 64 }: ButtonPulseProps) => (
  <Box component="span" role="status" sx={{ display: 'inline-flex', alignItems: 'center', width }}>
    <PulseLine loop height={24} strokeWidth={2.75} duration={1.4} color="currentColor" />
    <Box component="span" sx={visuallyHidden}>
      {label}
    </Box>
  </Box>
);

export default ButtonPulse;
