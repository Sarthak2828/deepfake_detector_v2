// Thin wrappers around the FastAPI backend contract. Every page imports
// from here rather than calling fetch() directly, so if the backend's
// routes ever change shape, this is the one file that needs updating.

export async function getHealth() {
  const res = await fetch('/health');
  if (!res.ok) throw new Error(`health ${res.status}`);
  return res.json();
}

export async function getStatus() {
  const res = await fetch('/status');
  if (!res.ok) throw new Error(`status ${res.status}`);
  return res.json();
}

export async function getMetrics() {
  const res = await fetch('/metrics');
  if (!res.ok) throw new Error(`metrics ${res.status}`);
  return res.json();
}

async function postVideo(endpoint, file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(endpoint, { method: 'POST', body: formData });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || `request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export function predict(file) {
  return postVideo('/predict', file);
}

export function predictDemo(file) {
  return postVideo('/predict/demo', file);
}

export async function analyzeVideoWithPolling(file, onProgress = null) {
  const formData = new FormData();
  formData.append('file', file);

  if (onProgress) {
    onProgress({ status: 'uploading', stage: 'Uploading video to pipeline...', progress: 5 });
  }

  const startRes = await fetch('/predict/jobs', {
    method: 'POST',
    body: formData,
  });
  const startData = await startRes.json().catch(() => ({}));
  if (!startRes.ok) {
    const err = new Error(startData.detail || `Upload failed (${startRes.status})`);
    err.status = startRes.status;
    throw err;
  }

  const jobId = startData.job_id;
  if (!jobId) {
    throw new Error('Backend did not return a job ID.');
  }

  const deadline = Date.now() + 180_000;
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    const pollRes = await fetch(`/predict/jobs/${encodeURIComponent(jobId)}`);
    const job = await pollRes.json().catch(() => ({}));
    if (!pollRes.ok) {
      throw new Error(job.detail || `Failed to check analysis status (${pollRes.status})`);
    }

    if (onProgress) {
      onProgress({
        status: job.status,
        stage: job.stage || 'Running hybrid video analysis...',
        progress: typeof job.progress === 'number' ? job.progress : 50,
      });
    }

    if (job.status === 'completed') {
      return job.result;
    }
    if (job.status === 'failed') {
      const err = new Error(job.error || 'Video analysis failed.');
      err.status = job.status_code || 500;
      throw err;
    }
  }

  throw new Error('Video analysis timed out while waiting for results.');
}
