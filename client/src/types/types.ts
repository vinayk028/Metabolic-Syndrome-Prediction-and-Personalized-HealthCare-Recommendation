/**
 * Type Definitions - All types in one place
 */

// ============ Patient & Assessment Types ============

// Measurements start empty (null) and are never filled with defaults:
// a blank must reach the model as "missing", not as a guessed value.
export type Gender = 'Men' | 'Women';

export interface PatientInfo {
    age: number | null;
    gender: Gender | null;
    /** Ever diagnosed — null until the patient answers yes or no */
    fattyLiver: boolean | null;
    hypertension: boolean | null;
    diabetes: boolean | null;
    systolicBP: number | null;
    diastolicBP: number | null;
    waistCircumference: number | null;
    /** The patient confirms the values are real measurements, not guesses */
    valuesConfirmed: boolean;
}

/** Fasting blood tests, in mg/dL. Any can be left blank. */
export interface AdditionalInfo {
    hdlCholesterol: number | null;
    triglyceride: number | null;
    fpg: number | null;
    /** YYYY-MM-DD, required when any lab is given */
    labDate: string | null;
}

/** The model's verdict (docs/APP_INTEGRATION.md, section 3). */
export type MetsStatus = 'meets_criteria' | 'does_not_meet_criteria' | 'higher_risk' | 'lower_risk';

export type CriterionKey = 'high waist' | 'high blood pressure' | 'high glucose' | 'high triglycerides' | 'low HDL';
export type CriterionState = 'met' | 'not met' | 'unknown';

/** One value that moves the risk most (the model leaves it out and measures the change). */
export interface MainFactor {
    /** The model's field label, e.g. "Waist (cm)" or "Ever diagnosed with fatty liver" */
    factor: string;
    effect: 'raises risk' | 'lowers risk';
    /** Change in probability, e.g. 0.411 = 41 points */
    change: number;
}

export interface PredictionResult {
    status: MetsStatus;
    /** true / false when certain, null while labs are missing */
    hasMetabolicSyndrome: boolean | null;
    /** The chance to display while the result is uncertain */
    probability: number;
    /** Severity only: the step-1 percentage, ignoring labs */
    basicProbability: number;
    message: string;
    criteria: Partial<Record<CriterionKey, CriterionState>>;
    missingTests: string[];
    mainFactors: MainFactor[];
    warnings: string[];
    note: string;
}

export interface SeverityResult {
    severity: number;
    riskLevel: string;
}

export interface Recommendations {
    dietPlan: string[];
    avoidList: string[];
    exercisePlan: string[];
    yogaPoses: string[];
}

export interface AssessmentResults extends PredictionResult {
    /** Only once metabolic syndrome is confirmed with all three labs */
    severity?: number;
    riskLevel?: string;
}

export interface ReportData {
    userInfo: Record<string, string | number>;
    results: AssessmentResults;
    recommendations: Recommendations;
}

export interface AssessmentInputParameters {
    age: number | null;
    gender: string | null;
    fattyLiver: boolean | null;
    hypertension: boolean | null;
    diabetes: boolean | null;
    systolicBP: number | null;
    diastolicBP: number | null;
    waistCircumference: number | null;
    hdlCholesterol?: number | null;
    triglyceride?: number | null;
    fpg?: number | null;
    labDate?: string | null;
}

// ============ User & Auth Types ============

export interface User {
    id: string;
    firstName: string;
    lastName: string;
    email: string;
    fullName: string;
    phone?: string;
    dateOfBirth?: string;
    gender?: string;
    address?: string;
    role: 'user' | 'admin';
    lastLogin?: string;
    assessmentHistory?: AssessmentHistoryItem[];
    createdAt: string;
}

export interface AssessmentHistoryItem {
    _id: string;
    date: string;
    /** Missing on assessments saved before the criteria-based model */
    status?: MetsStatus;
    probability: number;
    /** The model's five criteria; missing on older assessments */
    criteria?: Partial<Record<CriterionKey, CriterionState>>;
    /** Only set when metabolic syndrome was confirmed */
    severity?: number;
    riskLevel?: string;
    inputParameters?: AssessmentInputParameters;
    recommendations: Recommendations;
}

export interface AuthResponse {
    success: boolean;
    message: string;
    token?: string;
    user?: User;
    errors?: { msg: string; path: string }[];
}

export interface SignupData {
    firstName: string;
    lastName: string;
    email: string;
    password: string;
    confirmPassword: string;
}

export interface LoginData {
    email: string;
    password: string;
}

export interface UpdateProfileData {
    firstName?: string;
    lastName?: string;
    phone?: string;
    dateOfBirth?: string;
    gender?: string;
    address?: string;
}

export interface UpdatePasswordData {
    currentPassword: string;
    newPassword: string;
    confirmPassword: string;
}

// ============ News Types ============

export interface NewsArticle {
    title: string;
    description: string;
    content: string;
    url: string;
    image: string | null;
    source: string;
    publishedAt: string;
    author: string | null;
}

export interface NewsResponse {
    success: boolean;
    count: number;
    articles: NewsArticle[];
    message?: string;
}

// ============ Chat Types ============

export interface ChatMessage {
    id: string;
    role: 'user' | 'assistant';
    content: string;
    timestamp: Date;
}

export interface ChatResponse {
    success: boolean;
    response: string;
    message?: string;
}
