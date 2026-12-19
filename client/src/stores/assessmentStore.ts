/**
 * Assessment Store (Zustand)
 * Manages health assessment flow, form data, results & recommendations.
 *
 * Flow (docs/APP_INTEGRATION.md):
 *   0 Basics → predict (no labs)
 *       lower_risk                    → results, with the option to add labs
 *       higher_risk / meets_criteria  → 1
 *   1 Blood tests (any can be blank) → predict again with labs
 *       meets_criteria + all 3 labs   → severity
 *   2 Results
 */
import axios from 'axios';
import { create } from 'zustand';
import type {
    PatientInfo,
    AdditionalInfo,
    AssessmentResults,
    PredictionResult,
    Recommendations,
    AssessmentInputParameters,
} from '../types/types';
import {
    predictMetabolicSyndrome,
    calculateSeverity,
    getRecommendations,
    generateReport,
    downloadReport,
    saveAssessment,
} from '../services/api';

// ============ Default Values ============
// Every value starts empty: nothing is assumed on the patient's behalf.

const EMPTY_PATIENT_INFO: PatientInfo = {
    age: null,
    gender: null,
    fattyLiver: null,
    hypertension: null,
    diabetes: null,
    systolicBP: null,
    diastolicBP: null,
    waistCircumference: null,
    valuesConfirmed: false,
};

const EMPTY_ADDITIONAL_INFO: AdditionalInfo = {
    hdlCholesterol: null,
    triglyceride: null,
    fpg: null,
    labDate: null,
};

const EMPTY_RECOMMENDATIONS: Recommendations = {
    dietPlan: [],
    avoidList: [],
    exercisePlan: [],
    yogaPoses: [],
};

/** Plan used whenever there is no severity (not confirmed, or labs missing). */
const GENERAL_PLAN = 'Low Severity';

export const STEP = { BASICS: 0, LABS: 1, RESULTS: 2 } as const;

// ============ Store Interface ============

interface AssessmentState {
    // Form state
    activeStep: number;
    loading: boolean;
    error: string | null;
    /** Validation problems from the model, one per line */
    problems: string[];
    tabValue: number;
    termsAccepted: boolean;
    termsOpen: boolean;
    termsCheckbox: boolean;

    // Data
    patientInfo: PatientInfo;
    additionalInfo: AdditionalInfo;
    /** Result from the basics alone (step 1) */
    basicResult: PredictionResult | null;
    results: AssessmentResults | null;
    recommendations: Recommendations;

    // Actions — Form
    setPatientInfo: <K extends keyof PatientInfo>(field: K, value: PatientInfo[K]) => void;
    setAdditionalInfo: <K extends keyof AdditionalInfo>(field: K, value: AdditionalInfo[K]) => void;
    setTabValue: (value: number) => void;
    setError: (error: string | null) => void;
    setActiveStep: (step: number) => void;
    setTermsCheckbox: (value: boolean) => void;
    acceptTerms: () => void;

    // Actions — API flows
    predict: () => Promise<void>;
    submitLabs: () => Promise<void>;
    skipLabs: () => Promise<void>;
    downloadReport: () => Promise<void>;
    saveCurrentAssessment: () => Promise<void>;

    // Actions — Reset
    startNewAssessment: () => void;
}

// ============ Helpers ============

const isGiven = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v);

export const hasAnyLab = (a: AdditionalInfo) => [a.fpg, a.triglyceride, a.hdlCholesterol].some(isGiven);
export const hasAllLabs = (a: AdditionalInfo) => [a.fpg, a.triglyceride, a.hdlCholesterol].every(isGiven);

const buildInputParameters = (
    patientInfo: PatientInfo,
    additionalInfo: AdditionalInfo,
    includeLabs: boolean
): AssessmentInputParameters => ({
    age: patientInfo.age,
    gender: patientInfo.gender,
    fattyLiver: patientInfo.fattyLiver,
    hypertension: patientInfo.hypertension,
    diabetes: patientInfo.diabetes,
    systolicBP: patientInfo.systolicBP,
    diastolicBP: patientInfo.diastolicBP,
    waistCircumference: patientInfo.waistCircumference,
    ...(includeLabs
        ? {
              hdlCholesterol: additionalInfo.hdlCholesterol,
              triglyceride: additionalInfo.triglyceride,
              fpg: additionalInfo.fpg,
              labDate: additionalInfo.labDate,
          }
        : {}),
});

/** Turn an API failure into either the model's list of problems or one message. */
const describeError = (err: unknown, fallback: string): { error: string | null; problems: string[] } => {
    if (axios.isAxiosError(err)) {
        const data = err.response?.data as { problems?: string[]; message?: string } | undefined;
        if (data?.problems?.length) return { error: null, problems: data.problems };
        if (err.response && err.response.status < 500 && data?.message) return { error: data.message, problems: [] };
    }
    return { error: fallback, problems: [] };
};

// ============ Store ============

export const useAssessmentStore = create<AssessmentState>((set, get) => {
    /** Show a result: pick the plan, move to results, save. */
    const finish = async (results: AssessmentResults) => {
        const { patientInfo } = get();
        const plan = results.status === 'meets_criteria' && results.riskLevel ? results.riskLevel : GENERAL_PLAN;
        const recs = await getRecommendations(patientInfo.gender ?? 'Men', plan, patientInfo.age ?? 0);
        set({ results, recommendations: recs, activeStep: STEP.RESULTS, tabValue: 0 });
        await get().saveCurrentAssessment();
    };

    return {
        // Initial state
        activeStep: STEP.BASICS,
        loading: false,
        error: null,
        problems: [],
        tabValue: 0,
        termsAccepted: false,
        termsOpen: true,
        termsCheckbox: false,
        patientInfo: { ...EMPTY_PATIENT_INFO },
        additionalInfo: { ...EMPTY_ADDITIONAL_INFO },
        basicResult: null,
        results: null,
        recommendations: { ...EMPTY_RECOMMENDATIONS },

        // ---- Form actions ----
        setPatientInfo: (field, value) => set((s) => ({ patientInfo: { ...s.patientInfo, [field]: value } })),
        setAdditionalInfo: (field, value) => set((s) => ({ additionalInfo: { ...s.additionalInfo, [field]: value } })),
        setTabValue: (value) => set({ tabValue: value }),
        setError: (error) => set({ error, problems: [] }),
        setActiveStep: (step) => set({ activeStep: step, error: null, problems: [] }),
        setTermsCheckbox: (value) => set({ termsCheckbox: value }),
        acceptTerms: () => {
            if (get().termsCheckbox) {
                set({ termsAccepted: true, termsOpen: false });
            }
        },

        // ---- API flows ----

        /** Step 1: basics only. Step 1 can never rule MetS out. */
        predict: async () => {
            const { patientInfo } = get();
            set({ loading: true, error: null, problems: [] });
            try {
                const basicResult = await predictMetabolicSyndrome(patientInfo);
                set({ basicResult, results: null });
                if (basicResult.status === 'lower_risk') {
                    await finish(basicResult);
                } else {
                    set({ activeStep: STEP.LABS });
                }
            } catch (err) {
                console.error('Prediction error:', err);
                set(describeError(err, 'Failed to get prediction. Please make sure the server and prediction service are running.'));
            } finally {
                set({ loading: false });
            }
        },

        /** Step 2: basics + whichever labs were given. Severity only when confirmed with all three. */
        submitLabs: async () => {
            const { patientInfo, additionalInfo, basicResult } = get();
            if (!hasAnyLab(additionalInfo) && basicResult) {
                await get().skipLabs();
                return;
            }
            set({ loading: true, error: null, problems: [] });
            try {
                const result: AssessmentResults = await predictMetabolicSyndrome(patientInfo, additionalInfo);
                if (result.status === 'meets_criteria' && hasAllLabs(additionalInfo)) {
                    const { severity, riskLevel } = await calculateSeverity(patientInfo, additionalInfo);
                    result.severity = severity;
                    result.riskLevel = riskLevel;
                }
                await finish(result);
            } catch (err) {
                console.error('Lab assessment error:', err);
                set(describeError(err, 'Failed to assess your lab results. Please try again.'));
            } finally {
                set({ loading: false });
            }
        },

        /** Continue without blood tests: show the step-1 result. */
        skipLabs: async () => {
            const { basicResult } = get();
            if (!basicResult) return;
            set({ loading: true, error: null, problems: [], additionalInfo: { ...EMPTY_ADDITIONAL_INFO } });
            try {
                await finish(basicResult);
            } catch (err) {
                console.error('Recommendations error:', err);
                set(describeError(err, 'Failed to load your plan. Please try again.'));
            } finally {
                set({ loading: false });
            }
        },

        downloadReport: async () => {
            const { patientInfo, additionalInfo, results, recommendations } = get();
            if (!results) return;
            const yesNo = (v: boolean | null) => (v === null ? 'Not answered' : v ? 'Yes' : 'No');
            const mgdl = (v: number | null) => (isGiven(v) ? `${v} mg/dL` : 'Not tested');
            try {
                const userInfo: Record<string, string | number> = {
                    Age: patientInfo.age ?? '',
                    Gender: patientInfo.gender === 'Women' ? 'Female' : 'Male',
                    'Fatty Liver': yesNo(patientInfo.fattyLiver),
                    Hypertension: yesNo(patientInfo.hypertension),
                    Diabetes: yesNo(patientInfo.diabetes),
                    'Systolic BP': `${patientInfo.systolicBP} mmHg`,
                    'Diastolic BP': `${patientInfo.diastolicBP} mmHg`,
                    'Waist Circumference': `${patientInfo.waistCircumference} cm`,
                    'Fasting Glucose': mgdl(additionalInfo.fpg),
                    Triglycerides: mgdl(additionalInfo.triglyceride),
                    'HDL Cholesterol': mgdl(additionalInfo.hdlCholesterol),
                    ...(additionalInfo.labDate ? { 'Lab Date': additionalInfo.labDate } : {}),
                };
                const { report } = await generateReport({ userInfo, results, recommendations });
                downloadReport(report, 'MetS-Report.pdf');
            } catch (err) {
                console.error('Report error:', err);
                set({ error: 'Failed to generate report. Please try again.' });
            }
        },

        saveCurrentAssessment: async () => {
            // Guests can run an assessment; only signed-in users have somewhere to save it.
            // (The save endpoint is protected — calling it as a guest 401s and the API
            // interceptor would redirect them to /login, throwing away their result.)
            if (!localStorage.getItem('token')) return;

            const { patientInfo, additionalInfo, results, recommendations } = get();
            if (!results) return;
            const confirmed = results.status === 'meets_criteria' && results.riskLevel !== undefined;
            try {
                await saveAssessment({
                    status: results.status,
                    probability: results.probability,
                    criteria: results.criteria,
                    // Severity only exists once MetS is confirmed: never save "Low Severity" for anyone else.
                    ...(confirmed ? { severity: results.severity, riskLevel: results.riskLevel } : {}),
                    recommendations,
                    inputParameters: buildInputParameters(patientInfo, additionalInfo, hasAnyLab(additionalInfo)),
                });
            } catch (err) {
                console.error('Failed to save assessment:', err);
                // The API interceptor will handle 401 redirect to login
                if (!axios.isAxiosError(err) || err.response?.status !== 401) {
                    set({ error: 'Failed to save assessment. Please try again.' });
                }
            }
        },

        // ---- Reset ----
        startNewAssessment: () =>
            set({
                activeStep: STEP.BASICS,
                loading: false,
                error: null,
                problems: [],
                tabValue: 0,
                patientInfo: { ...EMPTY_PATIENT_INFO },
                additionalInfo: { ...EMPTY_ADDITIONAL_INFO },
                basicResult: null,
                results: null,
                recommendations: { ...EMPTY_RECOMMENDATIONS },
            }),
    };
});
