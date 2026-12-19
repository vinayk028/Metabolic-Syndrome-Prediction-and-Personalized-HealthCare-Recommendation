package com.mets.reportservice.model;

import lombok.Data;

@Data
public class AssessmentResults {

    /** meets_criteria, does_not_meet_criteria, higher_risk or lower_risk */
    private String status;
    private double probability;
    /** Only present once metabolic syndrome is confirmed with all three labs */
    private Double severity;
    private String riskLevel;
    private java.util.List<String> missingTests;
    /** The five criteria: "met", "not met" or "unknown" */
    private java.util.Map<String, String> criteria;
    private String note;
}
