/**
 * Metabolic Syndrome Routes
 * 
 * Flow:
 *   POST /predict          → Bayesian network status (meets / does not meet criteria, higher / lower risk)
 *   POST /severity         → Low/Medium/High, only once MetS is confirmed with all three labs
 *   POST /recommendations  → diet, exercise, yoga recommendations
 *   POST /report           → downloadable health report
 */

const express = require('express');
const router = express.Router();
const { asyncHandler } = require('../middlewares/middleware');
const metsController = require('../controllers/metsController');

router.post('/predict', asyncHandler(metsController.predict));
router.post('/severity', asyncHandler(metsController.severity));
router.post('/recommendations', asyncHandler(metsController.recommendations));
router.post('/report', asyncHandler(metsController.report));

module.exports = router;
