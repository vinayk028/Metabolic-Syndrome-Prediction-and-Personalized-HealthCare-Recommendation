import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('@/services/api', () => ({
  predictMetabolicSyndrome: vi.fn(),
  calculateSeverity: vi.fn(),
  getRecommendations: vi.fn().mockResolvedValue({ dietPlan: [], avoidList: [], exercisePlan: [], yogaPoses: [] }),
  generateReport: vi.fn(),
  downloadReport: vi.fn(),
  saveAssessment: vi.fn().mockResolvedValue({}),
}));

import { calculateSeverity, getRecommendations, predictMetabolicSyndrome, saveAssessment } from '@/services/api';
import { STEP, useAssessmentStore } from '@/stores/assessmentStore';
import type { PatientInfo, PredictionResult } from '@/types/types';

const PATIENT: PatientInfo = {
  age: 52,
  gender: 'Men',
  waistCircumference: 94,
  systolicBP: 138,
  diastolicBP: 88,
  hypertension: false,
  diabetes: false,
  fattyLiver: true,
  valuesConfirmed: true,
};

const result = (over: Partial<PredictionResult>): PredictionResult => ({
  status: 'higher_risk',
  hasMetabolicSyndrome: null,
  probability: 0.678,
  basicProbability: 0.678,
  message: '',
  criteria: {},
  missingTests: [],
  mainFactors: [],
  warnings: [],
  note: '',
  ...over,
});

const store = () => useAssessmentStore.getState();

beforeEach(() => {
  vi.mocked(saveAssessment).mockClear();
  vi.mocked(predictMetabolicSyndrome).mockReset();
  vi.mocked(calculateSeverity).mockReset();
  vi.mocked(getRecommendations).mockClear();
  localStorage.clear();
  store().startNewAssessment();
});

describe('initial state', () => {
  it('starts every value empty: nothing is assumed', () => {
    const { patientInfo, additionalInfo } = store();
    expect(Object.values(additionalInfo).every((v) => v === null)).toBe(true);
    expect(patientInfo).toMatchObject({
      age: null,
      gender: null,
      systolicBP: null,
      diastolicBP: null,
      waistCircumference: null,
      fattyLiver: null,
      hypertension: null,
      diabetes: null,
      valuesConfirmed: false,
    });
  });
});

describe('flow', () => {
  it('goes to blood tests after a higher-risk step 1', async () => {
    useAssessmentStore.setState({ patientInfo: PATIENT });
    vi.mocked(predictMetabolicSyndrome).mockResolvedValue(result({ status: 'higher_risk' }));
    await store().predict();
    expect(predictMetabolicSyndrome).toHaveBeenCalledWith(PATIENT);
    expect(store().activeStep).toBe(STEP.LABS);
  });

  it('shows a lower-risk step 1 straight away, with the general plan', async () => {
    useAssessmentStore.setState({ patientInfo: PATIENT });
    vi.mocked(predictMetabolicSyndrome).mockResolvedValue(result({ status: 'lower_risk', probability: 0.2 }));
    await store().predict();
    expect(store().activeStep).toBe(STEP.RESULTS);
    expect(getRecommendations).toHaveBeenCalledWith('Men', 'Low Severity', 52);
  });

  it('asks for severity only when confirmed with all three labs', async () => {
    useAssessmentStore.setState({
      patientInfo: PATIENT,
      basicResult: result({}),
      additionalInfo: { fpg: 105, triglyceride: 190, hdlCholesterol: 44, labDate: '2026-12-01' },
    });
    vi.mocked(predictMetabolicSyndrome).mockResolvedValue(result({ status: 'meets_criteria', probability: 1 }));
    vi.mocked(calculateSeverity).mockResolvedValue({ severity: 0.698, riskLevel: 'High Severity' });
    await store().submitLabs();
    expect(calculateSeverity).toHaveBeenCalledTimes(1);
    expect(store().results).toMatchObject({ status: 'meets_criteria', riskLevel: 'High Severity' });
    expect(getRecommendations).toHaveBeenCalledWith('Men', 'High Severity', 52);
  });

  it('gives no severity when a lab is still missing', async () => {
    useAssessmentStore.setState({
      patientInfo: PATIENT,
      basicResult: result({}),
      additionalInfo: { fpg: 105, triglyceride: null, hdlCholesterol: null, labDate: '2026-12-01' },
    });
    vi.mocked(predictMetabolicSyndrome).mockResolvedValue(result({ status: 'higher_risk', probability: 0.669 }));
    await store().submitLabs();
    expect(calculateSeverity).not.toHaveBeenCalled();
    expect(store().results?.riskLevel).toBeUndefined();
  });

  it('shows the model’s problems when values are invalid', async () => {
    const { AxiosError } = await import('axios');
    const err = new AxiosError('Bad Request', '400', undefined, undefined, {
      status: 400,
      data: { success: false, message: 'Invalid values', problems: ['Waist (cm) is required.'] },
    } as never);
    vi.mocked(predictMetabolicSyndrome).mockRejectedValue(err);
    await store().predict();
    expect(store().problems).toEqual(['Waist (cm) is required.']);
    expect(store().activeStep).toBe(STEP.BASICS);
  });
});

describe('saveCurrentAssessment', () => {
  it('does nothing for guests (no token), so they keep their result', async () => {
    useAssessmentStore.setState({ results: result({}) });
    await store().saveCurrentAssessment();
    expect(saveAssessment).not.toHaveBeenCalled();
  });

  it('saves the status, and no severity, when MetS is not confirmed', async () => {
    localStorage.setItem('token', 'test-token');
    useAssessmentStore.setState({ patientInfo: PATIENT, results: result({ status: 'does_not_meet_criteria', probability: 0 }) });
    await store().saveCurrentAssessment();
    const payload = vi.mocked(saveAssessment).mock.calls[0][0];
    expect(payload.status).toBe('does_not_meet_criteria');
    expect(payload).not.toHaveProperty('riskLevel');
    expect(payload).not.toHaveProperty('severity');
    expect(payload.inputParameters).not.toHaveProperty('fpg');
  });

  it('includes the labs and severity once confirmed', async () => {
    localStorage.setItem('token', 'test-token');
    useAssessmentStore.setState({
      patientInfo: PATIENT,
      additionalInfo: { fpg: 105, triglyceride: 190, hdlCholesterol: 44, labDate: '2026-12-01' },
      results: { ...result({ status: 'meets_criteria', probability: 1 }), severity: 0.698, riskLevel: 'High Severity' },
    });
    await store().saveCurrentAssessment();
    const payload = vi.mocked(saveAssessment).mock.calls[0][0];
    expect(payload).toMatchObject({ status: 'meets_criteria', severity: 0.698, riskLevel: 'High Severity' });
    expect(payload.inputParameters).toMatchObject({ fpg: 105, triglyceride: 190, hdlCholesterol: 44, labDate: '2026-12-01' });
  });
});

describe('saving the criteria', () => {
  it('sends the model’s criteria with the assessment', async () => {
    localStorage.setItem('token', 'test-token');
    const criteria = { 'high waist': 'met', 'high blood pressure': 'met', 'high glucose': 'not met',
      'high triglycerides': 'met', 'low HDL': 'not met' } as const;
    useAssessmentStore.setState({ patientInfo: PATIENT, results: result({ status: 'meets_criteria', criteria }) });
    await store().saveCurrentAssessment();
    expect(vi.mocked(saveAssessment).mock.calls[0][0].criteria).toEqual(criteria);
  });
});
