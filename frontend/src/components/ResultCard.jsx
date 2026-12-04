import Icon from './Icon.jsx';

const STATES = {
  REAL: { cls: 'result-real', title: 'Likely authentic' },
  FAKE: { cls: 'result-fake', title: 'Likely manipulated' },
  UNCERTAIN: { cls: 'result-uncertain', title: 'Inconclusive' },
};

const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const pct = (v) => (num(v) === null ? '—' : `${Math.round(v * 1000) / 10}%`);
const val = (v) => (num(v) === null ? '—' : String(v));

export default function ResultCard({ result, file, previewUrl, onReset }) {
  if (!result) return null;

  const cls = String(result.classification || result.prediction || '').toUpperCase();
  const state = STATES[cls] || STATES.UNCERTAIN;
  const known = !!STATES[cls];

  const branches = result.branch_scores || {};
  const forensic = result.forensic_signals || {};
  const meta = result.metadata || {};
  const warnings = Array.isArray(result.warnings) ? result.warnings : [];
  const reasons = Array.isArray(result.reasons) ? result.reasons : [];
  const time = result.processing_time_ms ?? meta.inference_time_ms;

  return (
    <section className="result" aria-labelledby="result-h" aria-live="polite">
      <div className="result-top">
        <div className={`result-verdict ${state.cls}`}>
          <div className="result-class">
            <i /> {known ? cls : 'Unrecognized result'}
          </div>
          <h2 id="result-h" className="result-title">{state.title}</h2>
          {result.verdict && <p style={{ color: 'var(--text-2)' }}>{result.verdict}</p>}

          {num(result.confidence) !== null && (
            <div className="result-conf">
              <b>{result.confidence}%</b>
              <span>model confidence</span>
            </div>
          )}
          <p className="result-note">
            Confidence is the higher of the two class probabilities returned by the model. It is an estimate for
            this clip, not proof of authenticity or manipulation.
          </p>
        </div>

        <div className="result-media">
          {previewUrl && <video src={previewUrl} controls preload="metadata" aria-label="Analyzed video" />}
          {file && <div className="name" title={file.name}>{file.name}</div>}
          {!previewUrl && <p className="muted" style={{ fontSize: 14 }}>Media preview unavailable.</p>}
        </div>
      </div>

      <div className="result-body">
        <div className="result-sec">
          <h3>Class probabilities</h3>
          <div className="prob">
            <ProbRow label="Real" value={result.real_probability} color="var(--real)" />
            <ProbRow label="Fake" value={result.fake_probability} color="var(--fake)" />
          </div>
        </div>

        {warnings.length > 0 && (
          <div className="result-sec">
            <div className="callout">
              <Icon name="alert" />
              <div>{warnings.map((w, i) => <p key={i}>{w}</p>)}</div>
            </div>
          </div>
        )}

        {Object.keys(branches).length > 0 && (
          <div className="result-sec">
            <h3>Branch signals</h3>
            <div className="signals">
              {branches.semantic_spatial && (
                <Signal
                  title="Semantic · EfficientNet-B0"
                  value={pct(branches.semantic_spatial.score)}
                  sub={`manipulation probability · ${branches.semantic_spatial.label ?? ''}`}
                />
              )}
              {branches.temporal_consistency && (
                <Signal
                  title="Temporal · ResNet-18 + LSTM"
                  value={pct(branches.temporal_consistency.score)}
                  sub={`manipulation probability · ${branches.temporal_consistency.label ?? ''}`}
                />
              )}
              {branches.distribution_distance && (
                <Signal
                  title="Mahalanobis distance"
                  value={val(branches.distribution_distance.mahalanobis_distance)}
                  sub="Ledoit-Wolf distance from the real reference"
                />
              )}
            </div>
          </div>
        )}

        {Object.keys(forensic).length > 0 && (
          <div className="result-sec">
            <h3>Forensic cues</h3>
            <div className="signals four">
              <Signal title="SRM residual noise" value={val(forensic.srm_residual_noise)} sub="Mean residual energy" />
              <Signal title="Texture entropy" value={val(forensic.texture_entropy)} sub="LBP texture statistic" />
              <Signal
                title="Landmark jitter"
                value={forensic.landmark_motion_valid ? val(forensic.facial_landmark_jitter) : 'Unavailable'}
                sub={forensic.landmark_motion_valid ? 'Facial landmark motion' : 'Face not tracked reliably'}
              />
              <Signal
                title="rPPG pulse ratio"
                value={forensic.rppg_valid ? val(forensic.rppg_biological_pulse_ratio) : 'Unavailable'}
                sub={forensic.rppg_valid ? 'Pulse spectral peak ratio' : 'Signal not recoverable'}
              />
            </div>
          </div>
        )}

        {reasons.length > 0 && (
          <div className="result-sec">
            <h3>Diagnostic summary</h3>
            <ul className="diag">
              {reasons.map((r, i) => <li key={i}><span>{r}</span></li>)}
            </ul>
          </div>
        )}

        <div className="meta-row">
          {result.video_id && <span>ID {result.video_id}</span>}
          {result.model_version && <span>Model {result.model_version}</span>}
          {num(time) !== null && <span>Processed in {(time / 1000).toFixed(1)} s</span>}
          {meta.device && <span>Device {meta.device}</span>}
          {meta.resolution && <span>{meta.resolution}</span>}
          {num(meta.duration_sec) !== null && <span>{meta.duration_sec.toFixed(1)} s clip</span>}
          {meta.frames_sampled != null && <span>{meta.frames_sampled} frames sampled</span>}
          {meta.fused_dim != null && <span>{meta.fused_dim}-D fused vector</span>}
        </div>
      </div>

      <div className="result-actions">
        <button type="button" className="btn btn-primary" onClick={onReset}>
          <Icon name="refresh" /> Analyze another file
        </button>
      </div>
    </section>
  );
}

function ProbRow({ label, value, color }) {
  const v = num(value);
  return (
    <div className="prob-row">
      <div className="top"><span>{label}</span><b>{pct(value)}</b></div>
      <div className="meter" role="img" aria-label={`${label} probability ${pct(value)}`}>
        <span style={{ width: `${v === null ? 0 : Math.max(0, Math.min(1, v)) * 100}%`, background: color }} />
      </div>
    </div>
  );
}

function Signal({ title, value, sub }) {
  return (
    <div className="signal">
      <span className="t">{title}</span>
      <span className="v">{value}</span>
      {sub && <span className="s">{sub}</span>}
    </div>
  );
}
