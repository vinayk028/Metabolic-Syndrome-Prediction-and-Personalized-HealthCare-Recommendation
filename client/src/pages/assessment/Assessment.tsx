/**
 * Assessment — guided check of the five metabolic-syndrome markers.
 *
 * Flow (driven by assessmentStore, see docs/APP_INTEGRATION.md):
 *   0 Basic information → predict (the model returns a status)
 *   1 Blood tests (any may be blank) → predict again; severity once MetS is confirmed with all 3
 *   2 Results & recommendations
 */
import type { ReactNode } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import {
  Alert,
  Button,
  Checkbox,
  FormControlLabel,
  Tab,
  Tabs,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import ArrowBackRoundedIcon from '@mui/icons-material/ArrowBackRounded';
import ArrowForwardRoundedIcon from '@mui/icons-material/ArrowForwardRounded';
import CheckRoundedIcon from '@mui/icons-material/CheckRounded';
import CloseRoundedIcon from '@mui/icons-material/CloseRounded';
import FileDownloadRoundedIcon from '@mui/icons-material/FileDownloadRounded';
import RestartAltRoundedIcon from '@mui/icons-material/RestartAltRounded';
import RestaurantRoundedIcon from '@mui/icons-material/RestaurantRounded';
import BlockRoundedIcon from '@mui/icons-material/BlockRounded';
import DirectionsRunRoundedIcon from '@mui/icons-material/DirectionsRunRounded';
import SelfImprovementRoundedIcon from '@mui/icons-material/SelfImprovementRounded';
import GppMaybeRoundedIcon from '@mui/icons-material/GppMaybeRounded';
import PersonRoundedIcon from '@mui/icons-material/PersonRounded';
import MedicalInformationRoundedIcon from '@mui/icons-material/MedicalInformationRounded';
import ScienceRoundedIcon from '@mui/icons-material/ScienceRounded';
import EventRoundedIcon from '@mui/icons-material/EventRounded';
import SpaceDashboardRoundedIcon from '@mui/icons-material/SpaceDashboardRounded';
import { useAssessmentStore, useAuthStore } from '../../stores';
import { STEP, hasAllLabs, hasAnyLab } from '../../stores/assessmentStore';
import { ButtonPulse, RangeBar, RiskBadge, RiskGauge } from '../../components/ui';
import { FACTORS, toRiskKey } from '../../theme/factors';
import { factorVar } from '../../theme/cssVars';
import { STATUS_LABEL, buildMarkerRows } from '../../theme/markers';
import type { MainFactor, MetsStatus } from '../../types/types';
import MeasureField from './MeasureField';
import TermsDialog from './TermsDialog';
import './Assessment.css';

const STEPS = ['Basic information', 'Blood tests', 'Your results'];

const SEVERITY_LABEL: Record<string, string> = { low: 'Low', medium: 'Moderate', high: 'High' };

/** Accepted ranges. Labs are wide so real results are never changed to fit. */
const RANGE = {
  age: [18, 110],
  systolicBP: [60, 260],
  diastolicBP: [30, 160],
  waistCircumference: [50, 200],
  fpg: [40, 600],
  triglyceride: [20, 2000],
  hdlCholesterol: [10, 150],
} as const;

const OUTCOME: Record<MetsStatus, { label: string; level: 'low' | 'medium' | 'high' }> = {
  meets_criteria: { label: 'Confirmed', level: 'high' },
  does_not_meet_criteria: { label: 'Not found', level: 'low' },
  higher_risk: { label: 'Higher risk', level: 'high' },
  lower_risk: { label: 'Lower risk, but not ruled out', level: 'low' },
};

/** Criteria the model needs met for metabolic syndrome (PredictionModel CRITERIA_NEEDED). */
const CRITERIA_NEEDED = 3;
const CRITERIA_TOTAL = 5;

/** "3 of 5 criteria met", plus how many are still unknown while labs are missing. */
const criteriaSummary = (criteria: Partial<Record<string, string>>) => {
  const states = Object.values(criteria);
  const met = states.filter((v) => v === 'met').length;
  const unknown = states.filter((v) => v === 'unknown').length;
  return { met, unknown, text: `${met} of ${CRITERIA_TOTAL} criteria met` };
};

/** "Waist (cm)" → "Waist"; "Ever diagnosed with fatty liver" → "Fatty liver diagnosis". */
const factorName = (label: string) => {
  const name = label.replace(/\s*\(.*?\)\s*$/, '');
  const dx = /^Ever diagnosed with (.+)$/i.exec(name);
  const text = dx ? `${dx[1]} diagnosis` : name;
  return text.charAt(0).toUpperCase() + text.slice(1);
};

const factorEffect = (f: MainFactor) => `${f.effect} by ${Math.round(Math.abs(f.change) * 100)} pts`;

const todayIso = () => new Date().toISOString().slice(0, 10);

const isOutOfRange = (value: number | null, min: number, max: number) =>
  value !== null && (value < min || value > max);

/* ── Small building blocks ─────────────────────────────────────────────── */

interface TabPanelProps {
  children?: ReactNode;
  index: number;
  value: number;
}

const TabPanel = ({ children, value, index }: TabPanelProps) => (
  <div role="tabpanel" hidden={value !== index} id={`as-plan-${index}`} aria-labelledby={`as-plan-tab-${index}`}>
    {value === index && <div className="as-plan__panel">{children}</div>}
  </div>
);

const Section = ({ icon, title, hint, children }: { icon: ReactNode; title: string; hint?: string; children: ReactNode }) => (
  <section className="as-section">
    <header className="as-section__head">
      <span className="as-section__icon" aria-hidden>
        {icon}
      </span>
      <div>
        <Typography component="h2" className="as-section__title">
          {title}
        </Typography>
        {hint && <p className="as-section__hint">{hint}</p>}
      </div>
    </header>
    {children}
  </section>
);

/** Yes / No question: nothing is selected until the patient answers. */
const DiagnosisQuestion = ({ label, value, onChange }: { label: string; value: boolean | null; onChange: (v: boolean) => void }) => {
  const id = `as-dx-${label.toLowerCase().replace(/[^a-z]+/g, '-')}`;
  return (
    <div className={`as-toggle as-toggle--question${value === true ? ' is-on' : ''}`}>
      <span className="as-toggle__label" id={id}>
        {label}
      </span>
      <ToggleButtonGroup
        exclusive
        size="small"
        aria-labelledby={id}
        value={value === null ? null : value ? 'yes' : 'no'}
        onChange={(_, v) => v && onChange(v === 'yes')}
        className="as-segment as-segment--compact"
      >
        <ToggleButton value="yes">Yes</ToggleButton>
        <ToggleButton value="no">No</ToggleButton>
      </ToggleButtonGroup>
    </div>
  );
};

/* ── Page ───────────────────────────────────────────────────────────────── */

const Assessment = () => {
  const {
    activeStep,
    loading,
    error,
    tabValue,
    termsAccepted,
    termsOpen,
    termsCheckbox,
    problems,
    patientInfo,
    additionalInfo,
    basicResult,
    results,
    recommendations,
    setPatientInfo,
    setAdditionalInfo,
    setTabValue,
    setError,
    setActiveStep,
    setTermsCheckbox,
    acceptTerms,
    predict,
    submitLabs,
    skipLabs,
    downloadReport: handleDownloadReport,
    startNewAssessment,
  } = useAssessmentStore();
  const isAuthenticated = useAuthStore((s) => s.isAuthenticated);
  const navigate = useNavigate();
  const location = useLocation();

  /** Leave without accepting: back to the previous in-app page, or Home if
   *  the assessment was opened directly (no in-app history to return to). */
  const exitAssessment = () => {
    if (location.key === 'default') navigate('/', { replace: true });
    else navigate(-1);
  };

  const showResults = activeStep === STEP.RESULTS && results !== null;
  const gender = patientInfo.gender;

  const basicsOutOfRange = (['age', 'systolicBP', 'diastolicBP', 'waistCircumference'] as const).some((k) =>
    isOutOfRange(patientInfo[k], RANGE[k][0], RANGE[k][1])
  );
  const labsOutOfRange = (['fpg', 'triglyceride', 'hdlCholesterol'] as const).some((k) =>
    isOutOfRange(additionalInfo[k], RANGE[k][0], RANGE[k][1])
  );
  const labDateMissing = hasAnyLab(additionalInfo) && !additionalInfo.labDate;

  const confirmed = results?.status === 'meets_criteria';
  const criteria = results ? criteriaSummary(results.criteria) : null;
  const severityKey = confirmed ? toRiskKey(results?.riskLevel) : null;
  const uncertain = results?.status === 'higher_risk' || results?.status === 'lower_risk';
  const markerRows = buildMarkerRows({
    gender: gender ?? 'Men',
    systolicBP: patientInfo.systolicBP,
    diastolicBP: patientInfo.diastolicBP,
    waistCircumference: patientInfo.waistCircumference,
    hdlCholesterol: additionalInfo.hdlCholesterol,
    triglyceride: additionalInfo.triglyceride,
    fpg: additionalInfo.fpg,
    criteria: results?.criteria,
  });

  const plan = [
    { label: 'Diet plan', icon: <RestaurantRoundedIcon />, items: recommendations.dietPlan, empty: 'No diet recommendations available.' },
    { label: 'Foods to limit', icon: <BlockRoundedIcon />, items: recommendations.avoidList, empty: 'No foods to limit listed.', avoid: true },
    { label: 'Exercise', icon: <DirectionsRunRoundedIcon />, items: recommendations.exercisePlan, empty: 'No exercise recommendations available.' },
    { label: 'Yoga', icon: <SelfImprovementRoundedIcon />, items: recommendations.yogaPoses, empty: 'No yoga recommendations available.' },
  ];

  return (
    <div className="as">
      {/* ── Header + progress ─────────────────────────────────────────── */}
      <header className="as-head">
        <div className="as-head__copy">
          <span className="as-eyebrow">Health assessment</span>
          <Typography variant="h2" component="h1" className="as-head__title">
            Check your <em className="vb-accent-text">metabolic risk</em>
          </Typography>
          <Typography className="as-head__sub">
            Takes about two minutes. Keep your latest check-up or blood-test numbers handy.
          </Typography>
        </div>

        <ol className="as-steps" aria-label="Progress">
          {STEPS.map((label, i) => {
            const state = i < activeStep || (showResults && i === STEPS.length - 1) ? 'done' : i === activeStep ? 'current' : 'todo';
            return (
              <li key={label} className={`as-steps__item is-${state}`} aria-current={state === 'current' ? 'step' : undefined}>
                <span className="as-steps__dot" aria-hidden>
                  {state === 'done' ? <CheckRoundedIcon /> : i + 1}
                </span>
                <span className="as-steps__label">{label}</span>
              </li>
            );
          })}
        </ol>
      </header>

      {(error || problems.length > 0) && (
        <Alert severity="error" className="as-alert" onClose={() => setError(null)}>
          {error}
          {problems.length > 0 && (
            <>
              <strong>Please check these values:</strong>
              <ul className="as-problems">
                {problems.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </>
          )}
        </Alert>
      )}

      {/* ── Step 1: basic information ─────────────────────────────────── */}
      {activeStep === STEP.BASICS && (
        <div className="as-card">
          <Section icon={<PersonRoundedIcon />} title="About you">
            <div className="as-grid as-grid--2">
              <MeasureField
                label="Age"
                unit="years"
                value={patientInfo.age}
                min={RANGE.age[0]}
                max={RANGE.age[1]}
                onChange={(v) => setPatientInfo('age', v)}
              />

              <div>
                <span className="as-label" id="as-gender-label">
                  Gender
                </span>
                <ToggleButtonGroup
                  exclusive
                  fullWidth
                  aria-labelledby="as-gender-label"
                  value={patientInfo.gender}
                  onChange={(_, v) => v && setPatientInfo('gender', v)}
                  className="as-segment"
                >
                  <ToggleButton value="Men">Male</ToggleButton>
                  <ToggleButton value="Women">Female</ToggleButton>
                </ToggleButtonGroup>
                <p className="as-note">The waist limit differs by gender.</p>
              </div>
            </div>
          </Section>

          <Section icon={<MedicalInformationRoundedIcon />} title="Existing diagnoses" hint="Has a doctor ever diagnosed any of these? Answer each one.">
            <div className="as-grid as-grid--3">
              <DiagnosisQuestion label="Fatty liver" value={patientInfo.fattyLiver} onChange={(v) => setPatientInfo('fattyLiver', v)} />
              <DiagnosisQuestion label="Hypertension" value={patientInfo.hypertension} onChange={(v) => setPatientInfo('hypertension', v)} />
              <DiagnosisQuestion label="Diabetes" value={patientInfo.diabetes} onChange={(v) => setPatientInfo('diabetes', v)} />
            </div>
          </Section>

          <Section icon={<ScienceRoundedIcon />} title="Measurements" hint="From your most recent check-up.">
            <div className="as-grid as-grid--3">
              <MeasureField
                factor="bloodPressure"
                label="Systolic blood pressure"
                unit="mmHg"
                value={patientInfo.systolicBP}
                min={RANGE.systolicBP[0]}
                max={RANGE.systolicBP[1]}
                onChange={(v) => setPatientInfo('systolicBP', v)}
              />
              <MeasureField
                factor="bloodPressure"
                label="Diastolic blood pressure"
                unit="mmHg"
                value={patientInfo.diastolicBP}
                min={RANGE.diastolicBP[0]}
                max={RANGE.diastolicBP[1]}
                onChange={(v) => setPatientInfo('diastolicBP', v)}
              />
              <MeasureField
                factor="waist"
                label="Waist circumference"
                unit="cm"
                decimals
                value={patientInfo.waistCircumference}
                min={RANGE.waistCircumference[0]}
                max={RANGE.waistCircumference[1]}
                onChange={(v) => setPatientInfo('waistCircumference', v)}
              />
            </div>
          </Section>

          <FormControlLabel
            className="as-confirm"
            control={
              <Checkbox
                checked={patientInfo.valuesConfirmed}
                onChange={(e) => setPatientInfo('valuesConfirmed', e.target.checked)}
              />
            }
            label="These values are real measurements or lab results, not guesses."
          />

          <div className="as-actions">
            <Button
              variant="gradient"
              size="large"
              onClick={predict}
              disabled={loading || !patientInfo.valuesConfirmed || basicsOutOfRange}
              endIcon={loading ? undefined : <ArrowForwardRoundedIcon />}
              className="as-primary"
            >
              {loading ? <ButtonPulse label="Checking your risk…" /> : 'Check my risk'}
            </Button>
          </div>
        </div>
      )}

      {/* ── Step 2: blood tests (any may be left blank) ──────────────── */}
      {activeStep === STEP.LABS && (
        <div className="as-card">
          <div className="as-callout" role="status">
            <GppMaybeRoundedIcon aria-hidden />
            <div>
              {basicResult?.status === 'meets_criteria' ? (
                <>
                  <strong>Your values already meet the criteria for metabolic syndrome.</strong>
                  <p>Add all three fasting blood tests so we can work out how severe it is and tailor your plan.</p>
                </>
              ) : basicResult?.status === 'higher_risk' ? (
                <>
                  <strong>Your result suggests a higher chance of metabolic syndrome ({Math.round(basicResult.probability * 100)}%).</strong>
                  <p>Only blood tests can confirm it or rule it out. Add the results you have; leave the rest blank.</p>
                </>
              ) : (
                <>
                  <strong>Blood tests can confirm metabolic syndrome or rule it out.</strong>
                  <p>Add the results you have; leave the rest blank.</p>
                </>
              )}
            </div>
          </div>

          <Section icon={<ScienceRoundedIcon />} title="Blood tests" hint="Fasting results, exactly as printed on your lab report.">
            <div className="as-grid as-grid--3">
              <MeasureField
                factor="glucose"
                label="Fasting glucose"
                unit="mg/dL"
                optional
                decimals
                value={additionalInfo.fpg}
                min={RANGE.fpg[0]}
                max={RANGE.fpg[1]}
                onChange={(v) => setAdditionalInfo('fpg', v)}
              />
              <MeasureField
                factor="triglycerides"
                label="Triglycerides"
                unit="mg/dL"
                optional
                decimals
                value={additionalInfo.triglyceride}
                min={RANGE.triglyceride[0]}
                max={RANGE.triglyceride[1]}
                onChange={(v) => setAdditionalInfo('triglyceride', v)}
              />
              <MeasureField
                factor="hdl"
                label="HDL cholesterol"
                unit="mg/dL"
                optional
                decimals
                value={additionalInfo.hdlCholesterol}
                min={RANGE.hdlCholesterol[0]}
                max={RANGE.hdlCholesterol[1]}
                onChange={(v) => setAdditionalInfo('hdlCholesterol', v)}
              />
            </div>
            <div className="as-grid as-grid--3 as-labdate">
              <div>
                <label htmlFor="as-lab-date" className="as-label">
                  <EventRoundedIcon fontSize="inherit" aria-hidden /> Date of the blood test
                </label>
                <TextField
                  fullWidth
                  id="as-lab-date"
                  type="date"
                  value={additionalInfo.labDate ?? ''}
                  onChange={(e) => setAdditionalInfo('labDate', e.target.value || null)}
                  error={labDateMissing}
                  helperText={labDateMissing ? 'Needed when you enter a lab result.' : 'Needed with any lab result.'}
                  slotProps={{ htmlInput: { max: todayIso() } }}
                />
              </div>
            </div>
          </Section>

          <div className="as-actions">
            <Button variant="outlined" size="large" onClick={() => setActiveStep(STEP.BASICS)} startIcon={<ArrowBackRoundedIcon />}>
              Back
            </Button>
            {basicResult && (
              <Button size="large" onClick={skipLabs} disabled={loading}>
                I don&apos;t have blood tests
              </Button>
            )}
            <Button
              variant="gradient"
              size="large"
              onClick={submitLabs}
              disabled={loading || labsOutOfRange || labDateMissing || !hasAnyLab(additionalInfo)}
              endIcon={loading ? undefined : <ArrowForwardRoundedIcon />}
              className="as-primary"
            >
              {loading ? <ButtonPulse label="Working out your result…" /> : 'See my result'}
            </Button>
          </div>
        </div>
      )}

      {/* ── Results & recommendations ─────────────────────────────────── */}
      {showResults && results && (
        <div className="as-results">
          {!isAuthenticated && (
            <div className="as-save">
              <p>
                <strong>Want to keep this result?</strong> Create a free account to save assessments and track your
                progress on your dashboard.
              </p>
              <div className="as-save__actions">
                <Button component={Link} to="/signup" variant="contained" size="small">
                  Create free account
                </Button>
                <Button component={Link} to="/login" size="small">
                  Sign in
                </Button>
              </div>
            </div>
          )}

          <div className="as-results__top">
            <section className="as-card as-score" aria-labelledby="as-score-title">
              <Typography id="as-score-title" component="h2" className="as-card__title">
                Your result
              </Typography>
              {uncertain ? (
                <RiskGauge
                  value={results.probability}
                  risk={results.status === 'higher_risk' ? 'high' : 'low'}
                  label="Chance of metabolic syndrome"
                  showBadge={false}
                />
              ) : (
                <div className={`as-verdict is-${OUTCOME[results.status].level}`}>
                  <span className="as-verdict__icon" aria-hidden>
                    {confirmed ? <GppMaybeRoundedIcon /> : <CheckRoundedIcon />}
                  </span>
                  <span className="as-verdict__label">Metabolic syndrome</span>
                  <strong className="as-verdict__value">{OUTCOME[results.status].label}</strong>
                  {criteria && (
                    <span className="as-verdict__criteria">
                      {criteria.text} · {CRITERIA_NEEDED} needed
                    </span>
                  )}
                </div>
              )}
              <dl className="as-score__facts">
                <div>
                  <dt>Metabolic syndrome</dt>
                  <dd>
                    <RiskBadge level={OUTCOME[results.status].level} label={OUTCOME[results.status].label} size="small" />
                  </dd>
                </div>
                {criteria && (
                  <div>
                    <dt>Criteria met</dt>
                    <dd className="as-score__count">
                      {criteria.met} / {CRITERIA_TOTAL}
                      {criteria.unknown > 0 && <small> · {criteria.unknown} not tested</small>}
                    </dd>
                  </div>
                )}
                {severityKey && (
                  <div>
                    <dt>Severity</dt>
                    <dd>
                      <RiskBadge level={severityKey} label={SEVERITY_LABEL[severityKey]} size="small" />
                    </dd>
                  </div>
                )}
              </dl>
              <p className="as-score__text">{results.message}</p>
              {confirmed && !severityKey && !hasAllLabs(additionalInfo) && (
                <p className="as-score__text">Add all three blood tests to see how severe it is.</p>
              )}
              {uncertain && results.mainFactors.length > 0 && (
                <div className="as-factors">
                  <strong>What moves your risk most</strong>
                  <ul>
                    {results.mainFactors.map((f) => (
                      <li key={f.factor} className={f.change > 0 ? 'is-up' : 'is-down'}>
                        <span className="as-factors__name">{factorName(f.factor)}</span>
                        <span className="as-factors__effect">{factorEffect(f)}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              {results.missingTests.length > 0 && (
                <div className="as-missing">
                  <p>
                    <strong>Tests still needed:</strong> {results.missingTests.join(', ')}
                  </p>
                  <Button variant="outlined" size="small" onClick={() => setActiveStep(STEP.LABS)} startIcon={<ScienceRoundedIcon />}>
                    Add blood test results
                  </Button>
                </div>
              )}
              {results.warnings.map((w) => (
                <Alert key={w} severity="warning" className="as-warning">
                  {w}
                </Alert>
              ))}
              <p className="as-disclaimer">{results.note}</p>
            </section>

            <section className="as-card as-markers" aria-labelledby="as-markers-title">
              <div className="as-card__head">
                <Typography id="as-markers-title" component="h2" className="as-card__title">
                  Your markers
                </Typography>
                <span className="as-card__meta">
                  {gender === 'Women' ? 'Female' : 'Male'} · {patientInfo.age} years
                </span>
              </div>
              <ul className="as-markers__list">
                {markerRows.map((m) => {
                  const F = FACTORS[m.key];
                  const Icon = F.icon;
                  return (
                    <li key={m.key} className="as-marker" style={{ ['--f' as string]: factorVar(m.key) }}>
                      <span className="as-marker__icon" aria-hidden>
                        <Icon />
                      </span>
                      <div className="as-marker__body">
                        <div className="as-marker__row">
                          <span className="as-marker__name">{F.label}</span>
                          <span className="as-marker__value">
                            {m.display} <small>{m.unit}</small>
                          </span>
                        </div>
                        <RangeBar
                          min={m.min}
                          max={m.max}
                          zones={m.zones}
                          value={m.value}
                          thickness={6}
                          label={`${F.label} ${m.display} ${m.unit}, ${STATUS_LABEL[m.status]}`}
                        />
                      </div>
                      <RiskBadge level={m.risk} label={STATUS_LABEL[m.status]} size="small" />
                    </li>
                  );
                })}
              </ul>
              {results.missingTests.length > 0 && (
                <p className="as-note">Add blood-test results to complete all five markers.</p>
              )}
            </section>
          </div>

          <section className="as-card as-plan" aria-labelledby="as-plan-title">
            <div className="as-card__head">
              <div>
                <Typography id="as-plan-title" component="h2" className="as-card__title">
                  Your personal plan
                </Typography>
                <p className="as-card__sub">Matched to your result. Small, steady changes make the biggest difference.</p>
              </div>
            </div>

            <Tabs
              value={tabValue}
              onChange={(_, v) => setTabValue(v)}
              variant="scrollable"
              scrollButtons="auto"
              allowScrollButtonsMobile
              className="as-plan__tabs"
              aria-label="Plan sections"
            >
              {plan.map((p, i) => (
                <Tab
                  key={p.label}
                  icon={p.icon}
                  iconPosition="start"
                  label={p.label}
                  id={`as-plan-tab-${i}`}
                  aria-controls={`as-plan-${i}`}
                />
              ))}
            </Tabs>

            {plan.map((p, i) => (
              <TabPanel key={p.label} value={tabValue} index={i}>
                {p.items.length > 0 ? (
                  <ul className={`as-plan__list${p.avoid ? ' is-avoid' : ''}`}>
                    {p.items.map((item, j) => (
                      <li key={j}>
                        <span className="as-plan__mark" aria-hidden>
                          {p.avoid ? <CloseRoundedIcon /> : <CheckRoundedIcon />}
                        </span>
                        {item}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="as-empty">{p.empty}</p>
                )}
              </TabPanel>
            ))}
          </section>

          <div className="as-actions as-actions--center">
            <Button variant="outlined" size="large" onClick={startNewAssessment} startIcon={<RestartAltRoundedIcon />}>
              Start new assessment
            </Button>
            {/* Only signed-in users have a saved history to go to; guests see the sign-up banner above. */}
            {isAuthenticated && (
              <Button
                component={Link}
                to="/dashboard"
                variant="outlined"
                size="large"
                startIcon={<SpaceDashboardRoundedIcon />}
              >
                Go to dashboard
              </Button>
            )}
            <Button
              variant="gradient"
              size="large"
              onClick={handleDownloadReport}
              startIcon={<FileDownloadRoundedIcon />}
              className="as-primary"
            >
              Download report (PDF)
            </Button>
          </div>
        </div>
      )}

      {/* ── Terms (with a way out) ───────────────────────────────── */}
      <TermsDialog
        open={termsOpen && !termsAccepted}
        checked={termsCheckbox}
        onCheck={setTermsCheckbox}
        onAccept={acceptTerms}
        onExit={exitAssessment}
      />
    </div>
  );
};

export default Assessment;
