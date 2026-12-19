package com.mets.reportservice.service;

import com.itextpdf.kernel.colors.ColorConstants;
import com.itextpdf.kernel.pdf.PdfDocument;
import com.itextpdf.kernel.pdf.PdfWriter;
import com.itextpdf.layout.Document;
import com.itextpdf.layout.element.List;
import com.itextpdf.layout.element.ListItem;
import com.itextpdf.layout.element.Paragraph;
import com.itextpdf.layout.properties.TextAlignment;
import com.mets.reportservice.model.AssessmentResults;
import com.mets.reportservice.model.Recommendations;
import com.mets.reportservice.model.ReportRequest;
import org.springframework.stereotype.Service;

import java.io.ByteArrayOutputStream;
import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.Map;

/**
 * Generates health reports in PDF format using iText7.
 * Single Responsibility: Only handles PDF content generation.
 */
@Service
public class PdfReportService {

    private static final float TITLE_SIZE = 20f;
    private static final float HEADING_SIZE = 14f;
    private static final float BODY_SIZE = 11f;

    public byte[] generate(ReportRequest request) {
        ByteArrayOutputStream outputStream = new ByteArrayOutputStream();

        try (PdfDocument pdf = new PdfDocument(new PdfWriter(outputStream));
             Document doc = new Document(pdf)) {

            String date = LocalDate.now().format(DateTimeFormatter.ofPattern("MMMM dd, yyyy"));

            // Title
            doc.add(new Paragraph("METABOLIC SYNDROME HEALTH PLAN")
                    .setFontSize(TITLE_SIZE).setBold().setTextAlignment(TextAlignment.CENTER));
            doc.add(new Paragraph("Generated on: " + date)
                    .setFontSize(BODY_SIZE).setTextAlignment(TextAlignment.CENTER));

            addPatientInfo(doc, request.getPatientInfo());
            addResults(doc, request.getResults());
            addRecommendations(doc, request.getRecommendations());
            addDisclaimer(doc);
        }

        return outputStream.toByteArray();
    }

    private void addPatientInfo(Document doc, Map<String, String> info) {
        doc.add(createHeading("PATIENT INFORMATION"));
        List list = new List();
        info.forEach((key, value) -> list.add(new ListItem(key + ": " + value)));
        doc.add(list);
    }

    private void addResults(Document doc, AssessmentResults results) {
        doc.add(createHeading("ASSESSMENT RESULTS"));
        String status = results.getStatus() == null ? "" : results.getStatus();
        boolean confirmed = "meets_criteria".equals(status);

        doc.add(new Paragraph("Metabolic Syndrome: " + outcomeLabel(status, results.getProbability())).setBold());

        if (results.getCriteria() != null && !results.getCriteria().isEmpty()) {
            long met = results.getCriteria().values().stream().filter("met"::equals).count();
            long unknown = results.getCriteria().values().stream().filter("unknown"::equals).count();
            doc.add(new Paragraph(String.format("Criteria met: %d of 5 (3 needed)%s", met,
                    unknown > 0 ? String.format(", %d not tested", unknown) : "")));
        }

        // Severity only exists once metabolic syndrome is confirmed with all three labs.
        if (confirmed && results.getSeverity() != null && results.getRiskLevel() != null) {
            doc.add(new Paragraph("Severity: " + results.getRiskLevel()).setBold());
            doc.add(new Paragraph(String.format("Severity Score: %.2f", results.getSeverity())));
        }

        if (results.getMissingTests() != null && !results.getMissingTests().isEmpty()) {
            doc.add(new Paragraph("Tests still needed: " + String.join(", ", results.getMissingTests())));
        }

        String note = results.getNote() != null ? results.getNote()
                : "This is a screening aid and does not replace a doctor's diagnosis.";
        doc.add(new Paragraph(note).setItalic().setFontSize(9));
    }

    private String outcomeLabel(String status, double probability) {
        switch (status) {
            case "meets_criteria":
                return "Confirmed";
            case "does_not_meet_criteria":
                return "Not found";
            case "higher_risk":
                return String.format("Higher risk (%.0f%%), not confirmed", probability * 100);
            case "lower_risk":
                return String.format("Lower risk (%.0f%%), but not ruled out", probability * 100);
            default:
                return String.format("%.1f%% probability", probability * 100);
        }
    }

    private void addRecommendations(Document doc, Recommendations rec) {
        doc.add(createHeading("HEALTH RECOMMENDATIONS"));
        addSection(doc, "Diet Plan", rec.getDietPlan());
        addSection(doc, "Foods to Avoid", rec.getAvoidList());
        addSection(doc, "Exercise Plan", rec.getExercisePlan());
        addSection(doc, "Yoga Poses", rec.getYogaPoses());
    }

    private void addSection(Document doc, String title, java.util.List<String> items) {
        if (items == null || items.isEmpty()) return;
        doc.add(new Paragraph(title).setFontSize(12f).setBold());
        List list = new List();
        items.forEach(item -> list.add(new ListItem(item)));
        doc.add(list);
    }

    private void addDisclaimer(Document doc) {
        doc.add(createHeading("DISCLAIMER"));
        doc.add(new Paragraph(
                "This health plan is for informational purposes only. " +
                "It is not a substitute for professional medical advice. " +
                "Always consult your physician.")
                .setFontSize(9f).setFontColor(ColorConstants.GRAY));
    }

    private Paragraph createHeading(String text) {
        return new Paragraph(text).setFontSize(HEADING_SIZE).setBold().setMarginTop(15f);
    }
}
