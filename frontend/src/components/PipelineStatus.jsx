import Icon from './Icon.jsx';

const STAGE_LABELS = {
  semantic: 'Semantic branch (EfficientNet-B0 · 256-D)',
  temporal: 'Temporal branch (ResNet-18 + 1-Layer LSTM · 256-D)',
  fusion: 'Fusion + Ledoit-Wolf (+1-D → 576-D) + RBF-SVM',
};

export default function PipelineStatus({ status, health, loading, onRetry }) {
  const stages = status?.stages || {};
  const localReady = !!status?.ready;
  const serverOnline = health?.status === 'ok' || !!status?.stages;
  const unreachable = !loading && !serverOnline;

  const badge = loading
    ? { cls: '', text: 'Checking…' }
    : localReady
      ? { cls: 'badge-real', text: 'Ready' }
      : serverOnline
        ? { cls: 'badge-real', text: 'Live API ready' }
        : { cls: 'badge-warn', text: 'Unreachable' };

  return (
    <section className="panel" aria-labelledby="status-h">
      <div className="panel-head">
        <h3 id="status-h">Service status</h3>
        <span className={`badge ${badge.cls}`} role="status">
          <span className="dot" />
          {badge.text}
        </span>
      </div>
      <div className="panel-body">
        {!unreachable && (
          <ul className="status-list">
            {Object.entries(STAGE_LABELS).map(([key, label]) => (
              <li key={key}>
                <span className={`status-dot ${loading ? '' : stages[key] ? 'ok' : 'bad'}`} />
                {label}
              </li>
            ))}
          </ul>
        )}
        <p className="muted" style={{ fontSize: 13.5, marginTop: unreachable ? 0 : 14 }}>
          {loading
            ? 'Contacting the inference service…'
            : localReady
              ? 'All local model checkpoints are loaded. Analysis runs on-server.'
              : serverOnline
                ? 'Backend is online. Video uploads run through the live detection job pipeline (/predict/jobs).'
                : status?.message || 'Could not reach the backend service. Wait a moment if the server is waking up.'}
        </p>
        {!loading && unreachable && onRetry && (
          <button type="button" className="btn btn-secondary" style={{ marginTop: 14, height: 34 }} onClick={onRetry}>
            <Icon name="refresh" /> Check again
          </button>
        )}
      </div>
    </section>
  );
}
