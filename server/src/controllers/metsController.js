const {config} = require('../config/config');
const metsService = require('../services/metsService');
const recommendationsService = require('../services/recommendationsService');
const reportService = require('../services/reportService');

// Fields the Bayesian network accepts (docs/APP_INTEGRATION.md, section 2).
// Missing values go through as null: never a default, so blanks are not read as "no" or 0.
const PATIENT_FIELDS = [
    'age', 'gender', 'waistCircumference', 'systolicBP', 'diastolicBP',
    'hypertension', 'diabetes', 'fattyLiver', 'valuesConfirmed',
    'fpg', 'triglyceride', 'hdlCholesterol', 'labDate',
];

const toPatient = (body = {}) =>
    Object.fromEntries(PATIENT_FIELDS.map((f) => [f, body[f] === undefined || body[f] === '' ? null : body[f]]));

const hasAllLabs = ({ fpg, triglyceride, hdlCholesterol }) =>
    [fpg, triglyceride, hdlCholesterol].every((v) => v !== null && v !== undefined && v !== '');

const predict = async (req, res) => {
    const result = await metsService.predictWithBayesianNetwork(toPatient(req.body));
    res.json(result);
};

const severity = async (req, res) => {
    const patient = toPatient(req.body);
    if (!hasAllLabs(patient)) {
        return res.status(400).json({ success: false, message: 'All three blood tests are needed for severity' });
    }

    // Ask the model again rather than trusting a probability sent by the browser.
    const result = await metsService.predictWithBayesianNetwork(patient);
    if (result.status !== 'meets_criteria') {
        return res.status(409).json({
            success: false,
            message: 'Severity is only calculated once metabolic syndrome is confirmed',
        });
    }

    const { gender, age, systolicBP, waistCircumference, fpg, triglyceride, hdlCholesterol } = patient;

    const score = metsService.calculateSeverityScore(
        gender, Number(age), Number(systolicBP), Number(waistCircumference),
        Number(fpg), Number(triglyceride), Number(hdlCholesterol));


    const value = metsService.calculateFinalSeverity(result.basicProbability, score);

    res.json({ severity: value, riskLevel: metsService.classifySeverity(value) });
};

const recommendations = async (req, res) => {
    const { gender, riskLevel, age } = req.body;

    if (!gender || !riskLevel || age === undefined) {
        return res.status(400).json({ error: 'gender, riskLevel, and age are required' });
    }

    const result = recommendationsService.getRecommendations(gender, riskLevel, parseInt(age));
    res.json(result);
};

const report = async (req, res) => {
    const { userInfo, results, recommendations } = req.body;

    if (!userInfo || !results) {
        return res.status(400).json({ error: 'userInfo and results are required' });
    }

    try {
        const base64Pdf = await reportService.generatePdfReport(userInfo, results, recommendations || {});
        res.json({ report: base64Pdf });
    } catch (error) {
        console.error('Report generation failed:', error);
        res.status(500).json({ error: 'Failed to generate report. Please ensure the Spring Boot report service is running on port 8081.' });
    }
};

const checkHealth = async (req, res) => {
    try {
        const pythonServiceHealth = await metsService.checkPythonServiceHealth();
        res.json({ status: 'ok', environment: config.nodeEnv, pythonService: pythonServiceHealth });
    } catch (error) {
        console.error('Health check failed:', error);
        res.status(500).json({ status: 'error', message: 'Health check failed', error: error.message });
    }
};

module.exports = { predict, severity, recommendations, report, checkHealth };