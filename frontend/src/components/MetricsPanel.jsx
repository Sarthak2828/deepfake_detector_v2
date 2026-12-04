import { useState } from 'react';
import { Link } from 'react-router-dom';
import Icon from './Icon.jsx';
import { REPORT_EVALUATION } from '../data/reportMetrics.js';

const pct = (v) => (typeof v === 'number' ? `${(v * 100).toFixed(2)}%` : '—');
const pct1 = (v) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : '—');
const dec3 = (v) => (typeof v === 'number' ? v.toFixed(3) : '—');

/** Compact evaluation summary card for the Analyze page sidebar, sourced directly from the report. */
export function MetricsSummaryCard() {
  const { headline: h, confusionMatrix: cm } = REPORT_EVALUATION;

  return (
    <section className="panel" aria-labelledby="eval-side-h">
      <div className="panel-head">
        <h3 id="eval-side-h">Evaluation metrics</h3>
        <span className="badge badge-accent">4-dataset report</span>
      </div>
      <div className="panel-body">
        <div className="side-metrics">
          <div><b>{pct(h.accuracy)}</b><span>Accuracy</span></div>
          <div><b>{pct(h.roc_auc)}</b><span>ROC-AUC</span></div>
          <div><b>{pct(h.balanced_accuracy)}</b><span>Balanced acc.</span></div>
          <div><b>{pct(h.macro_f1)}</b><span>Macro-F1</span></div>
          <div><b>{pct(h.eer)}</b><span>EER</span></div>
          <div><b>{pct(h.precision_fake)}</b><span>Precision (fake)</span></div>
        </div>

        <table className="cm-compact" aria-label="Test confusion matrix">
          <thead>
            <tr>
              <th scope="col" />
              <th scope="col">Pred. real</th>
              <th scope="col">Pred. fake</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Actual real</th>
              <td className="good">{cm.tn}</td>
              <td className="bad">{cm.fp}</td>
            </tr>
            <tr>
              <th scope="row">Actual fake</th>
              <td className="bad">{cm.fn}</td>
              <td className="good">{cm.tp}</td>
            </tr>
          </tbody>
        </table>

        <p className="muted" style={{ fontSize: 12.5, marginTop: 12, lineHeight: 1.5 }}>
          Held-out test partition: {cm.actualReal} real &middot; {cm.actualFake} fake ({cm.total.toLocaleString()} clips)
          across Celeb-DF v2, DFD, FaceForensics++ (c23) &amp; GenVidBench.
        </p>
        <div style={{ marginTop: 12 }}>
          <Link to="/architecture#evaluation" className="link-arrow" style={{ fontSize: 13.5 }}>
            Full report metrics &amp; ablation <Icon name="arrow" />
          </Link>
        </div>
      </div>
    </section>
  );
}

/** Renders every evaluation table and metric directly from the End-Semester Capstone Report. */
export default function MetricsPanel() {
  const [tab, setTab] = useState('datasets');
  const {
    headline: h,
    confusionMatrix: cm,
    datasetSummary: ds,
    majorityBaseline,
    perDatasetTest,
    ablation,
    crossDataset,
    compressionRobustness,
    relatedWork,
    hyperparameters,
    selectedC,
    valMacroF1,
  } = REPORT_EVALUATION;

  const headlineCards = [
    ['Accuracy', pct(h.accuracy)],
    ['Balanced accuracy', pct(h.balanced_accuracy)],
    ['ROC-AUC', pct(h.roc_auc)],
    ['Macro-F1', pct(h.macro_f1)],
    ['Equal Error Rate', pct(h.eer)],
    ['Precision (fake)', pct(h.precision_fake)],
    ['Recall (fake)', pct(h.recall_fake)],
    ['F1-score (fake)', pct(h.f1_fake)],
    ['Precision (real)', pct(h.precision_real)],
    ['Recall (real)', pct(h.recall_real)],
    ['F1-score (real)', pct(h.f1_real)],
    ['False-positive rate', pct(h.false_positive_rate)],
  ];

  return (
    <div className="stack-lg">
      <div className="metrics">
        {headlineCards.map(([label, value]) => (
          <div className="metric" key={label}>
            <b>{value}</b>
            <span>{label}</span>
          </div>
        ))}
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table className="cm">
          <caption className="sr-only">Confusion matrix of the full hybrid model (n = 1,062)</caption>
          <thead>
            <tr>
              <th scope="col" />
              <th scope="col">Predicted real</th>
              <th scope="col">Predicted fake</th>
              <th scope="col">Total</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Actual real</th>
              <td className="good">{cm.tn}</td>
              <td className="bad">{cm.fp}</td>
              <th>{cm.actualReal}</th>
            </tr>
            <tr>
              <th scope="row">Actual fake</th>
              <td className="bad">{cm.fn}</td>
              <td className="good">{cm.tp}</td>
              <th>{cm.actualFake}</th>
            </tr>
            <tr>
              <th scope="row">Total</th>
              <th>{cm.predReal}</th>
              <th>{cm.predFake}</th>
              <th>{cm.total.toLocaleString()}</th>
            </tr>
          </tbody>
        </table>
      </div>

      <p className="muted" style={{ fontSize: 14 }}>
        Held-out four-dataset test partition: <strong>{cm.total.toLocaleString()} clips</strong> ({cm.actualReal} real and{' '}
        {cm.actualFake} fake; 43.2% / 56.8%) drawn from Celeb-DF v2, DFD, FaceForensics++ (c23), and GenVidBench using
        identity-disjoint 70% / 15% / 15% splits ({ds.validTotal.toLocaleString()} valid cached videos total). RBF-SVM
        selected C = {selectedC} via 3-fold cross-validation on training embeddings (validation macro-F1 ={' '}
        {valMacroF1.toFixed(3)}).
      </p>

      <div className="stack">
        <div className="eval-tabs" role="tablist" aria-label="Report evaluation breakdowns">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'datasets'}
            className={`eval-tab${tab === 'datasets' ? ' active' : ''}`}
            onClick={() => setTab('datasets')}
          >
            Per-dataset &amp; baseline
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'ablation'}
            className={`eval-tab${tab === 'ablation' ? ' active' : ''}`}
            onClick={() => setTab('ablation')}
          >
            10-config ablation
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'robustness'}
            className={`eval-tab${tab === 'robustness' ? ' active' : ''}`}
            onClick={() => setTab('robustness')}
          >
            Cross-dataset &amp; compression
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'splits'}
            className={`eval-tab${tab === 'splits' ? ' active' : ''}`}
            onClick={() => setTab('splits')}
          >
            Datasets, splits &amp; setup
          </button>
        </div>

        {tab === 'datasets' && (
          <div className="eval-sub" role="tabpanel">
            <h3>Per-dataset test performance breakdown (Full Hybrid 576-D)</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Dataset slice</th>
                    <th scope="col">Test clips (Real/Fake)</th>
                    <th scope="col">Accuracy</th>
                    <th scope="col">Bal. acc.</th>
                    <th scope="col">Macro-F1</th>
                    <th scope="col">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {perDatasetTest.map((d) => (
                    <tr key={d.dataset} className={d.isCombined ? 'row-highlight' : undefined}>
                      <td>{d.dataset}</td>
                      <td>{d.clips}</td>
                      <td>{pct(d.accuracy)}</td>
                      <td>{pct(d.balanced_accuracy)}</td>
                      <td>{pct(d.macro_f1)}</td>
                      <td>{pct(d.roc_auc)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Comparison with majority-class reference (56.78% fake)</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Classifier</th>
                    <th scope="col">Accuracy</th>
                    <th scope="col">Balanced acc.</th>
                    <th scope="col">Macro-F1</th>
                    <th scope="col">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {majorityBaseline.map((row) => (
                    <tr
                      key={row.classifier}
                      className={row.isHybrid ? 'row-highlight' : row.isBaseline ? 'row-muted' : undefined}
                    >
                      <td>{row.classifier}</td>
                      <td>{pct(row.accuracy)}</td>
                      <td>{pct(row.balanced_accuracy)}</td>
                      <td>{pct(row.macro_f1)}</td>
                      <td>{pct(row.roc_auc)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Comparison with reported related work (architectural context, not directly comparable)</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Work</th>
                    <th scope="col">Evaluation data</th>
                    <th scope="col">Reported measure</th>
                  </tr>
                </thead>
                <tbody>
                  {relatedWork.map((rw) => (
                    <tr key={rw.work} className={rw.isOurs ? 'row-highlight' : undefined}>
                      <td>{rw.work}</td>
                      <td>{rw.data}</td>
                      <td>{rw.measure}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'ablation' && (
          <div className="eval-sub" role="tabpanel">
            <h3>Ten-configuration ablation study (test set, n = 1,062)</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Configuration</th>
                    <th scope="col">Dim.</th>
                    <th scope="col">Val. MF1</th>
                    <th scope="col">Accuracy</th>
                    <th scope="col">Bal. acc.</th>
                    <th scope="col">Macro-F1</th>
                    <th scope="col">ROC-AUC</th>
                    <th scope="col">EER</th>
                  </tr>
                </thead>
                <tbody>
                  {ablation.map((row) => (
                    <tr key={row.name} className={row.isFull ? 'row-highlight' : undefined}>
                      <td>{row.name}</td>
                      <td>{row.dim}</td>
                      <td>{dec3(row.val_macro_f1)}</td>
                      <td>{pct(row.accuracy)}</td>
                      <td>{pct(row.balanced_accuracy)}</td>
                      <td>{pct(row.macro_f1)}</td>
                      <td>{pct(row.roc_auc)}</td>
                      <td>{pct1(row.eer)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Confusion-matrix counts &amp; 95% Wilson score recall intervals</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Configuration</th>
                    <th scope="col">TN (R&rarr;R)</th>
                    <th scope="col">FP (R&rarr;F)</th>
                    <th scope="col">FN (F&rarr;R)</th>
                    <th scope="col">TP (F&rarr;F)</th>
                    <th scope="col">Prec. (real)</th>
                    <th scope="col">Errors</th>
                    <th scope="col">Real recall (95% CI)</th>
                    <th scope="col">Fake recall (95% CI)</th>
                  </tr>
                </thead>
                <tbody>
                  {ablation.map((row) => (
                    <tr key={row.name} className={row.isFull ? 'row-highlight' : undefined}>
                      <td>{row.name}</td>
                      <td>{row.tn}</td>
                      <td>{row.fp}</td>
                      <td>{row.fn}</td>
                      <td>{row.tp}</td>
                      <td>{pct(row.real_precision)}</td>
                      <td>{row.total_errors}</td>
                      <td>{row.real_recall_ci ?? '—'}</td>
                      <td>{row.fake_recall_ci ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'robustness' && (
          <div className="eval-sub" role="tabpanel">
            <h3>Cross-dataset &amp; Leave-One-Dataset-Out (LODO) ROC-AUC matrix</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Training source(s) \ Test target</th>
                    {crossDataset.targets.map((t) => (
                      <th scope="col" key={t}>{t}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {crossDataset.rows.map((row, rIdx) => (
                    <tr key={row.source} className={row.isLodo ? 'row-highlight' : undefined}>
                      <td>{row.source}</td>
                      {row.scores.map((s, cIdx) => (
                        <td key={cIdx} className={!row.isLodo && rIdx === cIdx ? 'diag-cell' : undefined}>
                          {pct1(s)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Compression robustness across FF++ tiers and H.264 re-encoding presets</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Condition / preset</th>
                    <th scope="col">Clips</th>
                    <th scope="col">ROC-AUC</th>
                    <th scope="col">Accuracy</th>
                    <th scope="col">Macro-F1</th>
                  </tr>
                </thead>
                <tbody>
                  {compressionRobustness.map((c) => (
                    <tr key={c.condition}>
                      <td>{c.condition}</td>
                      <td>{c.clips}</td>
                      <td>{pct(c.roc_auc)}</td>
                      <td>{pct(c.accuracy)}</td>
                      <td>{pct(c.macro_f1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'splits' && (
          <div className="eval-sub" role="tabpanel">
            <h3>Dataset selection &amp; identity-disjoint split breakdown ({ds.validTotal.toLocaleString()} valid clips)</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Dataset</th>
                    <th scope="col">Real avail / kept</th>
                    <th scope="col">Fake avail / kept</th>
                    <th scope="col">Kept</th>
                    <th scope="col">Train (R/F)</th>
                    <th scope="col">Val (R/F)</th>
                    <th scope="col">Test (R/F)</th>
                    <th scope="col">Valid total</th>
                  </tr>
                </thead>
                <tbody>
                  {ds.perDatasetSplits.map((row) => (
                    <tr key={row.dataset}>
                      <td>{row.dataset}</td>
                      <td>{row.realAvailKept}</td>
                      <td>{row.fakeAvailKept}</td>
                      <td>{row.keptTotal.toLocaleString()}</td>
                      <td>{row.train}</td>
                      <td>{row.val}</td>
                      <td>{row.test}</td>
                      <td>{row.validTotal.toLocaleString()}</td>
                    </tr>
                  ))}
                  <tr className="row-highlight">
                    <td>Total (373 pruned; 5.0%)</td>
                    <td>3,253</td>
                    <td>4,200</td>
                    <td>{ds.keptTotal.toLocaleString()}</td>
                    <td>2,142 / 2,814</td>
                    <td>459 / 603</td>
                    <td>459 / 603</td>
                    <td>{ds.validTotal.toLocaleString()}</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <h3>Partition summary (70% / 15% / 15%)</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Partition</th>
                    <th scope="col">Videos</th>
                    <th scope="col">Share</th>
                    <th scope="col">Real</th>
                    <th scope="col">Fake</th>
                  </tr>
                </thead>
                <tbody>
                  {ds.splits.map((s) => (
                    <tr key={s.partition} className={s.partition === 'Test' ? 'row-highlight' : undefined}>
                      <td>{s.partition}</td>
                      <td>{s.videos.toLocaleString()}</td>
                      <td>{s.share}</td>
                      <td>{s.real.toLocaleString()}</td>
                      <td>{s.fake.toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Training hyperparameters (config/config.yaml, seed = 42)</h3>
            <div className="eval-table-wrap">
              <table className="eval-table">
                <thead>
                  <tr>
                    <th scope="col">Parameter</th>
                    <th scope="col">Semantic</th>
                    <th scope="col">Temporal</th>
                    <th scope="col">Fusion</th>
                  </tr>
                </thead>
                <tbody>
                  {hyperparameters.map((hp) => (
                    <tr key={hp.param}>
                      <td>{hp.param}</td>
                      <td>{hp.semantic}</td>
                      <td>{hp.temporal}</td>
                      <td>{hp.fusion}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
