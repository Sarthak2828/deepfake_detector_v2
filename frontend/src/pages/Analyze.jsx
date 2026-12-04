import { useCallback, useEffect, useRef, useState } from 'react';
import { analyzeVideoWithPolling, getHealth, getStatus, predict } from '../api.js';
import Dropzone from '../components/Dropzone.jsx';
import ResultCard from '../components/ResultCard.jsx';
import PipelineStatus from '../components/PipelineStatus.jsx';
import { MetricsSummaryCard } from '../components/MetricsPanel.jsx';
import Icon from '../components/Icon.jsx';

const ALLOWED_EXTS_LIVE = ['.mp4', '.avi', '.mov', '.mkv', '.webm'];
const ALLOWED_EXTS_LOCAL = ['.mp4', '.avi', '.mov', '.mkv'];
const MAX_BYTES_LIVE = 100 * 1024 * 1024;
const MAX_BYTES_LOCAL = 200 * 1024 * 1024;

const fmtSize = (b) => (b >= 1024 * 1024 ? `${(b / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);
const fmtDur = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

/** Turn a thrown error into a title + body a person can act on. */
function describeError(err) {
  if (err?.name === 'TypeError') {
    return {
      title: 'Could not reach the server',
      body: 'The analysis service did not respond. If it was idle it may still be starting up. Wait a moment and try again.',
    };
  }
  const detail = err?.message;
  switch (err?.status) {
    case 400: return { title: 'This file could not be analyzed', body: detail };
    case 413: return { title: 'File too large', body: detail || 'The file exceeds the maximum upload size limit.' };
    case 502:
    case 504:
      return { title: 'The request timed out', body: detail || 'The server took too long to respond. Try a shorter clip, or try again shortly.' };
    case 503: return { title: 'Analysis is unavailable', body: detail || 'The detection service is not configured or unavailable on the server.' };
    default: return { title: 'Analysis failed', body: detail || 'An unexpected error occurred while analyzing the video.' };
  }
}

export default function Analyze() {
  const [status, setStatus] = useState(null);
  const [health, setHealth] = useState(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [duration, setDuration] = useState(null);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [jobProgress, setJobProgress] = useState(null);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const submitting = useRef(false);
  const resultRef = useRef(null);

  const loadStatus = useCallback(() => {
    setStatusLoading(true);
    Promise.allSettled([getStatus(), getHealth()])
      .then(([statusRes, healthRes]) => {
        if (statusRes.status === 'fulfilled') {
          setStatus(statusRes.value);
        } else {
          setStatus({ ready: false, message: 'Could not reach the backend status endpoint. The service may be starting up.' });
        }
        if (healthRes.status === 'fulfilled') {
          setHealth(healthRes.value);
        } else {
          setHealth(null);
        }
      })
      .finally(() => setStatusLoading(false));
  }, []);

  useEffect(loadStatus, [loadStatus]);

  useEffect(() => {
    if (!file) { setPreviewUrl(null); setDuration(null); return; }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Real elapsed time while the request is in flight.
  useEffect(() => {
    if (!busy) return;
    const start = Date.now();
    setElapsed(0);
    const id = setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => clearInterval(id);
  }, [busy]);

  useEffect(() => {
    if (result) resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [result]);

  const localModelsReady = !!status?.ready;
  const maxBytes = localModelsReady ? MAX_BYTES_LOCAL : MAX_BYTES_LIVE;
  const maxMb = localModelsReady ? 200 : 100;
  const allowedExts = localModelsReady ? ALLOWED_EXTS_LOCAL : ALLOWED_EXTS_LIVE;

  function onFile(f) {
    if (!f || busy) return;
    const dot = f.name.lastIndexOf('.');
    const ext = dot >= 0 ? f.name.slice(dot).toLowerCase() : '';
    setResult(null);
    setJobProgress(null);
    if (!allowedExts.includes(ext)) {
      setFile(null);
      setError({ title: 'Unsupported file format', body: `“${ext || 'unknown'}” is not supported. Please choose an MP4, AVI, MOV, MKV or WEBM video.` });
      return;
    }
    if (f.size > maxBytes) {
      setFile(null);
      setError({ title: 'File too large', body: `This file is ${fmtSize(f.size)}. The upload limit is ${maxMb} MB.` });
      return;
    }
    if (f.size === 0) {
      setFile(null);
      setError({ title: 'Empty file', body: 'The selected file contains no data.' });
      return;
    }
    setFile(f);
    setError(null);
  }

  function reset() {
    setFile(null);
    setResult(null);
    setError(null);
    setJobProgress(null);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function onAnalyze() {
    if (!file || submitting.current) return;
    submitting.current = true;
    setBusy(true);
    setError(null);
    setResult(null);
    setJobProgress(null);
    try {
      const data = localModelsReady
        ? await predict(file)
        : await analyzeVideoWithPolling(file, (prog) => setJobProgress(prog));
      setResult(data);
    } catch (err) {
      setError(describeError(err));
    } finally {
      submitting.current = false;
      setBusy(false);
    }
  }

  const canAnalyze = !!file && !busy;

  return (
    <>
      <section className="page-head">
        <div className="container">
          <div className="inner">
            <span className="eyebrow">Detect Media</span>
            <h1>Analyze a video</h1>
            <p className="lead">
              Upload a clip to check it for signs of manipulation or AI generation. The backend runs the detection
              pipeline and returns a classification with probabilities and diagnostic details.
            </p>
          </div>
        </div>
      </section>

      <section className="section-tight">
        <div className="container tool-grid">
          <div>
            <div className="panel">
              <div className="panel-head">
                <h2>{file ? 'Selected video' : 'Upload video'}</h2>
                <span className="badge">Video only</span>
              </div>
              <div className="panel-body">
                {!file ? (
                  <Dropzone onFile={onFile} disabled={busy} maxMb={maxMb} />
                ) : (
                  <>
                    <div className="file-row">
                      <span className="icon-box"><Icon name="film" /></span>
                      <div className="file-info">
                        <div className="file-name" title={file.name}>{file.name}</div>
                        <div className="file-meta">
                          <span>{fmtSize(file.size)}</span>
                          <span>{file.name.split('.').pop().toUpperCase()}</span>
                          {duration != null && <span>{fmtDur(duration)}</span>}
                        </div>
                      </div>
                      <div className="file-actions">
                        <label className="btn btn-secondary" aria-disabled={busy} style={{ cursor: busy ? 'not-allowed' : 'pointer' }}>
                          Replace
                          <input
                            type="file"
                            accept={allowedExts.join(',')}
                            hidden
                            disabled={busy}
                            onChange={(e) => { onFile(e.target.files[0]); e.target.value = ''; }}
                          />
                        </label>
                        <button type="button" className="btn btn-ghost" onClick={reset} disabled={busy} aria-label="Remove file">
                          <Icon name="x" /> Remove
                        </button>
                      </div>
                    </div>

                    {previewUrl && (
                      <div className="preview">
                        <video
                          src={previewUrl}
                          controls
                          preload="metadata"
                          aria-label="Preview of selected video"
                          onLoadedMetadata={(e) => Number.isFinite(e.target.duration) && setDuration(e.target.duration)}
                        />
                      </div>
                    )}
                  </>
                )}

                {error && (
                  <div className="alert alert-error" role="alert">
                    <Icon name="alert" />
                    <div>
                      <b>{error.title}</b>
                      {error.body}
                      {file && !busy && (
                        <div>
                          <button type="button" className="btn btn-secondary" onClick={() => { loadStatus(); onAnalyze(); }}>
                            <Icon name="refresh" /> Try again
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {busy && (
                  <div className="processing" role="status">
                    <div className="processing-head">
                      <span className="spinner dark" />
                      {jobProgress?.stage || 'Analyzing video'}
                      <span className="elapsed">
                        {typeof jobProgress?.progress === 'number' ? `${jobProgress.progress}% · ` : ''}
                        {fmtDur(elapsed)}
                      </span>
                    </div>
                    <div className="indeterminate" />
                    <ul>
                      <li>Uploading and sampling frames across the video stream</li>
                      <li>Running frame-level and facial manipulation checks</li>
                      <li>Fusing scores and computing calibrated class probabilities</li>
                    </ul>
                    <p className="muted" style={{ fontSize: 13, marginTop: 12 }}>
                      Longer clips take longer. Keep this tab open until the result appears.
                    </p>
                  </div>
                )}

                <div className="action-row">
                  <button type="button" className="btn btn-primary btn-lg" disabled={!canAnalyze} onClick={onAnalyze}>
                    {busy ? (<><span className="spinner" /> Analyzing…</>) : (<>Analyze Media <Icon name="arrow" /></>)}
                  </button>
                  {!file && !busy && <span className="hint">Select a video to begin.</span>}
                </div>
              </div>
            </div>
          </div>

          <aside className="side" aria-label="Tool information">
            <PipelineStatus status={status} health={health} loading={statusLoading} onRetry={loadStatus} />

            <MetricsSummaryCard />

            <section className="panel" aria-labelledby="req-h">
              <div className="panel-head"><h3 id="req-h">Requirements</h3></div>
              <div className="panel-body">
                <dl className="kv">
                  <div><dt>Formats</dt><dd>MP4 · AVI · MOV · MKV{localModelsReady ? '' : ' · WEBM'}</dd></div>
                  <div><dt>Max size</dt><dd>{maxMb} MB</dd></div>
                  <div><dt>Media type</dt><dd>Video</dd></div>
                  <div><dt>Best results</dt><dd>Visible face</dd></div>
                </dl>
              </div>
            </section>

            <section className="panel" aria-labelledby="read-h">
              <div className="panel-head"><h3 id="read-h">Reading the result</h3></div>
              <div className="panel-body">
                <ul className="legend">
                  <li><span className="badge badge-real"><span className="dot" />Real</span>Signals are consistent with authentic footage.</li>
                  <li><span className="badge badge-warn"><span className="dot" />Uncertain</span>The model is near its decision boundary. Review manually.</li>
                  <li><span className="badge badge-fake"><span className="dot" />Fake</span>Signals suggest manipulation or AI generation.</li>
                </ul>
              </div>
            </section>
          </aside>
        </div>

        <div className="container" ref={resultRef}>
          <ResultCard result={result} file={file} previewUrl={previewUrl} onReset={reset} />
        </div>
      </section>
    </>
  );
}
