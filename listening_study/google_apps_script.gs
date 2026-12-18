/**
 * ToneSafe Listening Study — Free Google Sheet Auto-Collector
 * 1. Create a blank Google Sheet.
 * 2. Click Extensions -> Apps Script -> paste this entire file -> Save.
 * 3. Click Deploy -> New deployment -> Web app:
 *      - Execute as: Me
 *      - Who has access: Anyone
 * 4. Copy the Web App URL and paste it into listening_study/site/config.js (SUBMIT_URL).
 */
function doGet() {
  return ContentService
    .createTextOutput(JSON.stringify({ status: "ready", message: "ToneSafe Google Sheet collector is live!" }))
    .setMimeType(ContentService.MimeType.JSON);
}

function doPost(e) {
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getActiveSheet();
  if (sheet.getLastRow() === 0) {
    sheet.appendRow([
      "received_at", "participant_id", "language", "background",
      "device", "mos_form", "tone_form", "started_at", "finished_at", "payload_json"
    ]);
  }
  var raw = e.postData ? e.postData.contents : "{}";
  var data = JSON.parse(raw);
  sheet.appendRow([
    new Date().toISOString(),
    data.participant_id || "",
    data.language || "",
    data.background || "",
    data.device || "",
    data.mos_form,
    data.tone_form,
    data.started_at || "",
    data.finished_at || "",
    raw
  ]);
  return ContentService
    .createTextOutput(JSON.stringify({ status: "ok" }))
    .setMimeType(ContentService.MimeType.JSON);
}
