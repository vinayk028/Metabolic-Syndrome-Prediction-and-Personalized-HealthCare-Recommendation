/**
 * Metabolic Syndrome Service
 *
 * Flow:
 *   1. predict()  → calls the Python service → criteria-based Bayesian network
 *                  → returns a status: meets_criteria, does_not_meet_criteria,
 *                    higher_risk or lower_risk (the model decides, not a threshold here)
 *   2. severity() → only when status is meets_criteria and all three labs are in:
 *                  basicProbability + cMetS_S score → Low / Medium / High Severity
 *
 * See docs/APP_INTEGRATION.md.
 */

const { config } = require('../config/config');

// ==================== Constants ====================

// cMetS_S Coefficients by gender and age group (from research paper)
const CMETS_COEFFICIENTS = {
    Men: {
        '20-39': { intercept: -1.79, sbp: 0.0016, wc: 0.0045, fpg: 0.0017, logTg: 0.24, hdlC: -0.0042 },
        '40-60': { intercept: -1.67, sbp: 0.0007, wc: 0.0034, fpg: 0.0014, logTg: 0.25, hdlC: -0.0042 },
        'default': { intercept: -2.28, sbp: 0.0019, wc: 0.0067, fpg: 0.0027, logTg: 0.28, hdlC: -0.0054 },
    },
    Women: {
        '20-39': { intercept: -2.43, sbp: 0.0039, wc: 0.0066, fpg: 0.004, logTg: 0.28, hdlC: -0.0052 },
        '40-60': { intercept: -2.37, sbp: 0.001, wc: 0.0021, fpg: 0.0015, logTg: 0.41, hdlC: -0.004 },
        'default': { intercept: -4.13, sbp: 0.0065, wc: 0.012, fpg: 0.007, logTg: 0.39, hdlC: -0.006 },
    },
    Other: {
        '20-39': { intercept: -2.34, sbp: 0.003, wc: 0.0061, fpg: 0.0032, logTg: 0.29, hdlC: -0.0055 },
        '40-60': { intercept: -1.94, sbp: 0.0006, wc: 0.0019, fpg: 0.0011, logTg: 0.33, hdlC: -0.003 },
        'default': { intercept: -3.39, sbp: 0.0044, wc: 0.0099, fpg: 0.0054, logTg: 0.36, hdlC: -0.0063 },
    },
};

// ==================== Helper Functions ====================

const getAgeGroupKey = (age) => {
    if (age >= 20 && age <= 39) return '20-39';
    if (age >= 40 && age <= 60) return '40-60';
    return 'default';
};

// ==================== Core Functions ====================

/**
 * Ask the Bayesian network about a patient. Labs (mg/dL) are optional; send null when missing.
 * Returns the full model response: { status, hasMetabolicSyndrome, probability, basicProbability,
 * message, criteria, missingTests, mainFactors, warnings, note }.
 * Invalid values throw an error with statusCode 400 and the model's `problems` list.
 */
const predictWithBayesianNetwork = async (patient) => {
    const response = await fetch(`${config.pythonServiceUrl}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patient),
    });

    const data = await response.json().catch(() => ({}));

    if (response.status === 400) {
        const error = new Error(data.error || 'Invalid values');
        error.statusCode = 400;
        error.problems = Array.isArray(data.problems) ? data.problems : [];
        throw error;
    }

    if (!response.ok || data.error) {
        throw new Error(`Python service error: ${response.status}`);
    }

    return data;
};

/**
 * Calculate cMetS_S severity score from clinical markers.
 * Uses published coefficients based on gender and age group.
 */
const calculateSeverityScore = (gender, age, sbp, wc, fpg, tg, hdlC) => {
    const logTg = Math.log(tg);
    const genderKey = gender === 'Men' || gender === 'Women' ? gender : 'Other';
    const c = CMETS_COEFFICIENTS[genderKey][getAgeGroupKey(age)];

    return c.intercept + c.sbp * sbp + c.wc * wc + c.fpg * fpg + c.logTg * logTg + c.hdlC * hdlC;
};

/**
 * Combine the network's basic (step 1) probability + cMetS_S score into final severity (0 to 0.99).
 */
const calculateFinalSeverity = (probability, B) => {
    return Math.min(0.99, Math.max(0, probability + B));
};

/**
 * Classify severity into Low / Medium / High.
 */
const classifySeverity = (severity) => {
    if (severity <= 0.30) return 'Low Severity';
    if (severity <= 0.60) return 'Medium Severity';
    return 'High Severity';
};

/**
 * Health check for the Python prediction service.
 */
const checkPythonServiceHealth = async () => {
    try {
        const response = await fetch(`${config.pythonServiceUrl}/health`);
        const data = await response.json();
        return data.status === 'ok' ? 'running' : 'error';
    } catch {
        return 'not running';
    }
};

module.exports = {
    predictWithBayesianNetwork,
    calculateSeverityScore,
    calculateFinalSeverity,
    classifySeverity,
    checkPythonServiceHealth,
};
