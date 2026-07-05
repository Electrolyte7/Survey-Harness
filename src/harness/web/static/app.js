const STAGES = ["plan", "read", "synthesize", "figures", "write", "verify", "polish", "overview"];

const form = document.querySelector("#jobForm");
const topicInput = document.querySelector("#topicInput");
const mockInput = document.querySelector("#mockInput");
const generateButton = document.querySelector("#generateButton");
const charCount = document.querySelector("#charCount");
const errorBox = document.querySelector("#errorBox");
const jobStatus = document.querySelector("#jobStatus");
const currentStage = document.querySelector("#currentStage");
const timeline = document.querySelector("#timeline");
const resultArea = document.querySelector("#resultArea");
const downloadBar = document.querySelector("#downloadBar");
const resultTitle = document.querySelector("#resultTitle");
const resultMeta = document.querySelector("#resultMeta");
const downloadMdButton = document.querySelector("#downloadMdButton");
const downloadPdfButton = document.querySelector("#downloadPdfButton");

let currentJobId = null;
let pollTimer = null;
let markdownUrl = null;
let pdfUrl = null;

initialize();

function initialize() {
  renderTimeline(STAGES.map((name) => ({ name, status: "pending" })));
  updateCharCount();
  topicInput.addEventListener("input", updateCharCount);
  form.addEventListener("submit", submitJob);
  downloadMdButton.addEventListener("click", downloadMarkdown);
  downloadPdfButton.addEventListener("click", downloadPdf);
}

async function submitJob(event) {
  event.preventDefault();
  const topic = topicInput.value.trim();
  clearError();

  if (!topic) {
    showError("Topic must not be empty.");
    return;
  }

  setBusy(true);
  currentJobId = null;
  markdownUrl = null;
  pdfUrl = null;
  downloadBar.hidden = true;
  jobStatus.textContent = "Queued";
  currentStage.textContent = "Starting";
  resultArea.innerHTML = "";
  renderTimeline(STAGES.map((name) => ({ name, status: "pending" })));
  clearPoll();

  try {
    const response = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic, mock: mockInput.checked }),
    });

    if (!response.ok) {
      throw new Error(await errorMessage(response));
    }

    const data = await response.json();
    currentJobId = data.job_id;
    pollJob();
    pollTimer = window.setInterval(pollJob, 900);
  } catch (error) {
    setBusy(false);
    jobStatus.textContent = "Failed";
    currentStage.textContent = "Error";
    showError(error.message);
  }
}

async function pollJob() {
  if (!currentJobId) {
    return;
  }

  try {
    const response = await fetch(`/api/jobs/${currentJobId}`);
    if (!response.ok) {
      throw new Error(await errorMessage(response));
    }
    const job = await response.json();
    jobStatus.textContent = capitalize(job.status);
    currentStage.textContent = job.current_stage ? capitalize(job.current_stage) : stageCaption(job.status);
    renderTimeline(job.stages);

    if (job.status === "done") {
      clearPoll();
      setBusy(false);
      await loadResult();
    } else if (job.status === "failed") {
      clearPoll();
      setBusy(false);
      showError(job.error || "Pipeline failed.");
    }
  } catch (error) {
    clearPoll();
    setBusy(false);
    jobStatus.textContent = "Failed";
    currentStage.textContent = "Error";
    showError(error.message);
  }
}

async function loadResult() {
  const response = await fetch(`/api/jobs/${currentJobId}/result`);
  if (!response.ok) {
    throw new Error(await errorMessage(response));
  }
  const data = await response.json();
  resultArea.innerHTML = data.html;
  resultTitle.textContent = data.topic;
  resultMeta.textContent = `Job ${currentJobId}`;
  markdownUrl = data.markdown_download_url;
  pdfUrl = data.pdf_download_url;
  downloadBar.hidden = false;
}

function renderTimeline(stages) {
  timeline.innerHTML = "";
  stages.forEach((stage, index) => {
    const item = document.createElement("div");
    item.className = `stage ${stage.status}`;
    item.innerHTML = `
      <span class="stage-index">${index + 1}</span>
      <span class="stage-name">${stage.name}</span>
      <span class="stage-status">${stage.status}</span>
    `;
    timeline.appendChild(item);
  });
}

function downloadMarkdown() {
  if (markdownUrl) {
    window.location.href = markdownUrl;
  }
}

async function downloadPdf() {
  if (!pdfUrl) {
    return;
  }

  clearError();
  try {
    const response = await fetch(pdfUrl);
    if (response.status === 501) {
      expandSectionsForPrint();
      window.print();
      return;
    }
    if (!response.ok) {
      throw new Error(await errorMessage(response));
    }
    const blob = await response.blob();
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `survey_${currentJobId}.pdf`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(link.href);
  } catch (error) {
    showError(error.message);
  }
}

function expandSectionsForPrint() {
  document.querySelectorAll("details.survey-section").forEach((section) => {
    section.open = true;
  });
}

function setBusy(isBusy) {
  generateButton.disabled = isBusy;
  generateButton.textContent = isBusy ? "Generating" : "Generate";
}

function clearPoll() {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function clearError() {
  errorBox.textContent = "";
  errorBox.hidden = true;
}

async function errorMessage(response) {
  try {
    const data = await response.json();
    return data.detail || data.error || response.statusText;
  } catch (_error) {
    return response.statusText || "Request failed.";
  }
}

function updateCharCount() {
  charCount.textContent = `${topicInput.value.trim().length} / 200`;
}

function stageCaption(status) {
  if (status === "queued") {
    return "Queued";
  }
  if (status === "done") {
    return "Complete";
  }
  if (status === "failed") {
    return "Failed";
  }
  return "Running";
}

function capitalize(value) {
  if (!value) {
    return "";
  }
  return value.charAt(0).toUpperCase() + value.slice(1);
}
