import { describe, expect, it } from 'vitest';
import { screen } from '@testing-library/react';
import { Button } from '@mui/material';
import { renderWithProviders } from '../../utils/render';
import { ButtonPulse } from '@/components/ui';

describe('ButtonPulse', () => {
  it('announces what is happening while the line is decorative', () => {
    renderWithProviders(
      <Button>
        <ButtonPulse label="Signing in…" />
      </Button>,
    );
    expect(screen.getByRole('status')).toHaveTextContent('Signing in…');
    expect(screen.getByRole('button', { name: 'Signing in…' })).toBeInTheDocument();
  });
});
